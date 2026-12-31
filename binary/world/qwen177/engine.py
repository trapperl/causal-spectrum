"""Causal Qwen3 eager inference. A pass can share each disk read across layouts."""
from pathlib import Path

import numpy as np

from . import rounding
from .structure import (EMBED, FINAL, READ, PRE, POST, Q, K, V, O, QN, KN,
                        GATE, UP, DOWN, take)


def _weight(w):
    return rounding.unpack(w) if isinstance(w, tuple) else w


def _linear(x, w):
    return x @ _weight(w).T


def _norm(x, weight, eps, mass=None):
    if isinstance(x, np.ndarray):
        variance = np.average(x*x, axis=-1, weights=mass)[..., None]
        return weight * (x / np.sqrt(variance + eps))
    import torch
    y = x.float()
    if mass is None:
        variance = y.square().mean(-1, keepdim=True)
    else:
        mult = torch.as_tensor(mass, device=x.device)
        variance = (y.square() * mult).sum(-1, keepdim=True) / mult.sum()
    return weight * (y * torch.rsqrt(variance + eps)).to(x.dtype)


def _rotary(x, theta):
    t, d = x.shape[-2:]
    a, b = x[..., :d//2], x[..., d//2:]
    if isinstance(x, np.ndarray):
        phi = np.outer(np.arange(t), theta ** (-np.arange(0, d, 2) / d))
        c, s = np.cos(phi).astype(x.dtype), np.sin(phi).astype(x.dtype)
        return np.concatenate((a*c-b*s, b*c+a*s), axis=-1)
    import torch
    freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    phi = torch.outer(torch.arange(t, device=x.device).float(), freq)
    c, s = phi.cos().to(x.dtype), phi.sin().to(x.dtype)
    return torch.cat((a*c-b*s, b*c+a*s), dim=-1)


def _attention(q, k, v, route):
    k, v = take(k, 1, route), take(v, 1, route)
    t, d = q.shape[-2:]
    score = (q @ k.swapaxes(-1, -2)) * d**-0.5
    if isinstance(q, np.ndarray):
        score[..., np.triu(np.ones((t, t), bool), 1)] = -np.inf
        p = np.exp(score - score.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
    else:
        import torch
        mask = torch.ones((t, t), device=q.device, dtype=torch.bool).triu_(1)
        score.masked_fill_(mask, -torch.inf)
        p = torch.softmax(score, dim=-1, dtype=torch.float32).to(q.dtype)
    return p @ v


def block(plan, i, w, x, observe=None):
    b, t = x.shape[:2]
    eps, theta = plan.config["rms_norm_eps"], plan.config["rope_theta"]
    y = _norm(x, w[PRE], eps, plan.mass)

    def project(key):
        return _linear(y, w[key]).reshape(b, t, -1, plan.d).swapaxes(1, 2)

    q = _rotary(_norm(project(Q), w[QN], eps), theta)
    k = _rotary(_norm(project(K), w[KN], eps), theta)
    z = _attention(q, k, project(V), plan.routing[i])
    heads = z.swapaxes(1, 2).reshape(b, t, -1)
    h = x + _linear(heads, w[O])
    y = _norm(h, w[POST], eps, plan.mass)
    g = _linear(y, w[GATE])
    if isinstance(x, np.ndarray):
        g = g / (1 + np.exp(-g))
    else:
        import torch
        g = torch.nn.functional.silu(g)
    neurons = g * _linear(y, w[UP])
    out = h + _linear(neurons, w[DOWN])
    if observe is not None:
        observe(i, w, x, out, heads, neurons)
    return out


def _parts(src, plan, device):
    yield "embed", {EMBED: plan.embedding(src.get(EMBED, device))}
    for i in plan.layers:
        yield str(i), plan.layer(i, src.layer(i, device))
    gamma, read = plan.final(src.get(FINAL, device), src.get(READ, device))
    yield "read", {FINAL: gamma, READ: read}


def _size(w):
    if isinstance(w, tuple):
        return sum(map(_size, w))
    return w.nbytes


class Model:
    """Pass a verified source for streaming or reload a compact directory."""

    def __init__(self, src, plan, device, check=lambda: None):
        self.src, self.plan, self.device, self.check = src, plan, device, check
        self.resident = None
        self.nbytes = plan.nbytes

    def parts(self):
        if self.resident is not None:
            yield from self.resident.items()
        elif isinstance(self.src, Path):
            from safetensors.torch import load_file
            for key in ["embed", *map(str, self.plan.layers), "read"]:
                yield key, load_file(str(self.src / (key + ".safetensors")), device=str(self.device))
        else:
            yield from _parts(self.src, self.plan, self.device)

    def materialize(self, path):
        """Write surviving BF16 tensors only. Reload is tested independently."""
        from safetensors.torch import save_file
        path.mkdir()
        total = 0
        for key, weights in self.parts():
            self.check()
            total += sum(map(_size, weights.values()))
            save_file(weights, str(path / (key + ".safetensors")))
            del weights
        if total != self.plan.nbytes:
            raise ValueError("export byte mismatch")

    def load(self, rounded=False):
        if self.resident is not None or (rounded and self.plan.edits):
            raise ValueError("only round the original once")
        resident, total = {}, 0
        for key, weights in self.parts():
            self.check()
            if rounded:
                weights = {k: rounding.pack(v) if v.ndim == 2 else v for k, v in weights.items()}
            total += sum(map(_size, weights.values()))
            resident[key] = weights
            del weights
        if not rounded and total != self.plan.nbytes:
            raise ValueError("resident byte mismatch")
        self.resident, self.nbytes = resident, total
        return self

    def forecasts(self, batches, first=-1, count=1, observe=None):
        """Return a generator of [prefix, vocabulary] matrices in batch-major order.

        Right-padding is causal and excluded from all readouts. Only the first
        layout feeds discovery. All layouts share the same source traversal.
        """
        if not batches or count < 1:
            raise ValueError("empty forecast")
        states = []
        for key, w in self.parts():
            self.check()
            if key == "embed":
                emb = _weight(w[EMBED])
                for ids in batches:
                    if not isinstance(emb, np.ndarray):
                        import torch
                        ids = torch.as_tensor(ids, dtype=torch.long, device=emb.device)
                    if ids.ndim != 2 or min(ids.shape) == 0:
                        raise ValueError("bad batch geometry")
                    states.append(emb[ids])
                del emb
            elif key == "read":
                for x in states:
                    start = first if first >= 0 else x.shape[1] + first
                    if start < 0 or start + count > x.shape[1]:
                        raise ValueError("forecast outside history")
                    y = _norm(x[:, start:start+count], w[FINAL],
                              self.plan.config["rms_norm_eps"], self.plan.mass)
                    logits = _linear(y, w[READ]).reshape(-1, self.plan.config["vocab_size"])
                    if not isinstance(logits, np.ndarray):
                        logits = logits.float().cpu().numpy()
                    if not np.isfinite(logits).all():
                        raise FloatingPointError("nonfinite output")
                    yield logits
                    del logits
            else:
                for j in range(len(states)):
                    states[j] = block(self.plan, int(key), w, states[j],
                                      observe if j == 0 else None)
            del w
            self.check()

    def predict(self, ids, first=-1, count=1):
        result, = self.forecasts([ids], first, count)
        return result
