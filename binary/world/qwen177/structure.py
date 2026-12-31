"""Physical slices in original coordinates. No masking or sparsity accounting."""
from dataclasses import dataclass

import numpy as np

EMBED = "model.embed_tokens.weight"
FINAL = "model.norm.weight"
READ = "lm_head.weight"
PRE = "input_layernorm.weight"
POST = "post_attention_layernorm.weight"
Q, K, V, O = ("self_attn." + s + "_proj.weight" for s in "qkvo")
GATE, UP, DOWN = ("mlp." + s + "_proj.weight" for s in ("gate", "up", "down"))
QN, KN = ("self_attn." + s + "_norm.weight" for s in "qk")


@dataclass(frozen=True)
class Edit:
    kind: str
    layer: int = -1
    drop: int = -1
    keep: int = -1


def take(x, dim, ids):
    if ids is None:
        return x
    if isinstance(x, np.ndarray):
        return np.take(x, ids, axis=dim)
    import torch
    return x.index_select(dim, torch.as_tensor(ids, device=x.device, dtype=torch.long))


def _indices(n, removed):
    if not removed:
        return None
    return np.delete(np.arange(n), sorted(removed))


class Plan:
    """Q may become unevenly grouped. Maintain a map to the surviving KV rows."""

    def __init__(self, config, edits=()):
        self.config, self.edits = config, tuple(edits)
        h = config["hidden_size"]
        n = config["num_hidden_layers"]
        self.d = config["head_dim"]
        self.q = config["num_attention_heads"]
        self.k = config["num_key_value_heads"]
        self.m = config["intermediate_size"]
        if self.q % self.k or self.d % 2:
            raise ValueError("invalid geometry")
        self.group = self.q // self.k
        self.skip = set()
        self.neurons = [set() for _ in range(n)]
        self.heads = [set() for _ in range(n)]
        self.folds = {}
        for e in self.edits:
            i, j = e.layer, e.drop
            if e.kind == "residual":
                if (i != -1 or j == e.keep or not 0 <= min(j, e.keep) or
                        max(j, e.keep) >= h or
                        {j, e.keep}.intersection(set(self.folds) | set(self.folds.values()))):
                    raise ValueError("overlapping contrast")
                self.folds[j] = e.keep
            elif not 0 <= i < n or i in self.skip or e.keep != -1:
                raise ValueError("invalid or removed layer")
            elif e.kind == "layer" and j == -1:
                self.skip.add(i)
            elif (e.kind == "neuron" and 0 <= j < self.m and j not in self.neurons[i]
                  and len(self.neurons[i]) < self.m - 1):
                self.neurons[i].add(j)
            elif e.kind in ("head", "kv"):
                if not 0 <= j < (self.q if e.kind == "head" else self.k):
                    raise ValueError("invalid head")
                ids = {j} if e.kind == "head" else set(range(j*self.group, (j+1)*self.group))
                before = len(self.heads[i])
                self.heads[i].update(ids)
                if not before < len(self.heads[i]) < self.q:
                    raise ValueError("empty attention or no removal")
            else:
                raise ValueError("invalid edit")
        self.layers = [i for i in range(n) if i not in self.skip]
        self.width = h - len(self.folds)
        self.channels = _indices(h, self.folds)
        self.mass = None
        if self.folds:
            # RMS still accounts for both members of an identified pair.
            self.mass = np.ones(h, np.float32)
            self.mass[list(self.folds.values())] += 1
            self.mass = self.mass[self.channels]
        self.routing = {}
        self.slices = {}
        size = (2 * config["vocab_size"] + 1) * self.width
        for i in self.layers:
            q = [a for a in range(self.q) if a not in self.heads[i]]
            kv = sorted({a // self.group for a in q})
            self.routing[i] = [kv.index(a // self.group) for a in q]
            def rows(ids, total):
                if len(ids) == total:
                    return None
                return (np.array(ids)[:, None] * self.d + np.arange(self.d)).ravel()
            self.slices[i] = (rows(q, self.q), rows(kv, self.k),
                              _indices(self.m, self.neurons[i]))
            size += self.width * (2 + 2*self.d*(len(q)+len(kv)) +
                                  3*(self.m - len(self.neurons[i]))) + 2*self.d
        self.nbytes = 2 * size

    def _read(self, x, gamma):
        # Identify h_drop with h_keep. Absorb the two RMS scales into the
        # surviving column. The retained gamma there becomes one, even if zero.
        z = take(x, 1, self.channels)
        for j, k in self.folds.items():
            dst = int(np.searchsorted(self.channels, k))
            if isinstance(x, np.ndarray):
                z[:, dst] = x[:, k]*gamma[k] + x[:, j]*gamma[j]
            else:
                z[:, dst] = x[:, k].float()*gamma[k].float() + x[:, j].float()*gamma[j].float()
        return z

    def _gamma(self, x):
        y = take(x, 0, self.channels)
        for k in self.folds.values():
            y[int(np.searchsorted(self.channels, k))] = 1
        return y

    def embedding(self, x):
        return take(x, 1, self.channels)

    def final(self, gamma, weight):
        return self._gamma(gamma), self._read(weight, gamma)

    def layer(self, i, w):
        q, kv, mlp = self.slices[i]
        if not self.folds and q is None and mlp is None:
            return w
        out = {PRE: self._gamma(w[PRE]), POST: self._gamma(w[POST]), QN: w[QN], KN: w[KN]}
        for key, rows, norm in ((Q, q, PRE), (K, kv, PRE), (V, kv, PRE),
                                (GATE, mlp, POST), (UP, mlp, POST)):
            out[key] = self._read(take(w[key], 0, rows), w[norm])
        for key, cols in ((O, q), (DOWN, mlp)):
            out[key] = take(take(w[key], 0, self.channels), 1, cols)
        return out
