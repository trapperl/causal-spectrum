"""Four shared linear maps. The discovery path always uses the original block."""
import numpy as np

from ..qwen177.engine import _attention, _norm, _rotary
from ..qwen177.structure import PRE, POST, QN, KN, O
from .fit import fit_pair, Unsupported
from .shared import GROUPS

ARMS = ("walk", "svd")
MODES = ("bf16", "fp32")
PATHS = tuple((arm, mode) for arm in ARMS for mode in MODES)
NAMES = ("qkv", "out", "gate_up", "down")


def _float(x):
    return x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.float()


def _store(x):
    """The NumPy backend emulates BF16 on finite miniature fixtures only."""
    if isinstance(x, np.ndarray):
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
    import torch
    return x.to(torch.bfloat16).contiguous()


def _stack(w, group):
    if len(group) == 1:
        return w[group[0]]
    if isinstance(w[group[0]], np.ndarray):
        return np.concatenate([w[k] for k in group])
    import torch
    return torch.cat([w[k] for k in group])


def linear(x, pair, mode):
    """Only the FP32 diagnostic skips rounding between the two products."""
    left, right = pair
    if mode == "fp32":
        return (_float(x) @ right.T) @ left.T
    if mode != "bf16":
        raise ValueError("unexpected compute mode")
    if isinstance(x, np.ndarray):
        return _store(_store(_store(x) @ right.T) @ left.T)
    import torch
    if any(t.dtype != torch.bfloat16 for t in (x, left, right)):
        raise ValueError("expected physical BF16 tensors")
    mid = x @ right.T
    if mid.dtype != torch.bfloat16:
        raise ValueError("missing intermediate rounding")
    return mid @ left.T


def _project(x, pair, mode):
    y = linear(x, pair, mode)
    # Restore the original BF16 interface to norms, nonlinearities and residuals.
    if mode == "fp32" and not isinstance(x, np.ndarray):
        return y.to(x.dtype)
    return y


def apply_layer(plan, i, norms, x, factors, mode):
    """No original dense weights, heads or gated products enter this path."""
    b, t = x.shape[:2]
    eps, theta = plan.config["rms_norm_eps"], plan.config["rope_theta"]
    qkv, out, gate_up, down = factors
    y = _norm(x, norms[PRE], eps)
    both = _project(y, qkv, mode)
    q_end = plan.q * plan.d
    k_end = q_end + plan.k * plan.d

    def heads(z):
        return z.reshape(b, t, -1, plan.d).swapaxes(1, 2)

    q = _rotary(_norm(heads(both[..., :q_end]), norms[QN], eps), theta)
    k = _rotary(_norm(heads(both[..., q_end:k_end]), norms[KN], eps), theta)
    z = _attention(q, k, heads(both[..., k_end:]), plan.routing[i])
    h = x + _project(z.swapaxes(1, 2).reshape(b, t, -1), out, mode)
    gu = _project(_norm(h, norms[POST], eps), gate_up, mode)
    g, up = gu[..., :plan.m], gu[..., plan.m:]
    if isinstance(g, np.ndarray):
        g = g / (1 + np.exp(-g))
    else:
        import torch
        g = torch.nn.functional.silu(g)
    return h + _project(g * up, down, mode)


def inputs(plan, w, x, heads, neurons, first):
    """Recover the exact discovery input to each original linear group."""
    eps = plan.config["rms_norm_eps"]
    pre = _norm(x, w[PRE], eps)
    post = _norm(x + heads @ w[O].T, w[POST], eps)
    return tuple(z[:, first:].reshape(-1, z.shape[-1]) for z in (pre, heads, post, neurons))


def _energy(x):
    if isinstance(x, np.ndarray):
        return float(np.sum(x*x, dtype=np.float64))
    import torch
    return float(x.square().sum(dtype=torch.float64).item())


def errors(group, w, x, paths):
    """Measure like-for-like relative errors at each original map input."""
    result, targets = {}, {}
    for key in group:
        name = key.split(".")[1].split("_")[0]
        target = targets[key] = _float(x) @ _float(w[key]).T
        scale = _energy(target)
        if not 0 < scale < float("inf"):
            raise FloatingPointError("unsupported projection")
        result[name] = dict(energy=scale)
    for (arm, mode), pair in paths.items():
        # Keep the large gated projection temporary to one execution at a time.
        got = linear(x, pair, mode)
        offset = 0
        total, norm = 0., 0.
        for key in group:
            name = key.split(".")[1].split("_")[0]
            count = len(w[key])
            target = targets[key]
            diff = _energy(_float(got[:, offset:offset+count]) - target)
            if not np.isfinite(diff):
                raise FloatingPointError("nonfinite projected response")
            base = result[name]["energy"]
            result[name][arm+"_"+mode] = (diff / base)**.5
            total += diff
            norm += base
            offset += count
        if offset != got.shape[1]:
            raise ValueError("wrong stacked projection")
        result.setdefault("group", {})[arm+"_"+mode] = (total / norm)**.5
        del got, target
    return result


def fit_layer(w, samples, rank, check, record):
    """Fit and freeze both arms from discovery only. Each fit has four groups."""
    paths = {key: [] for key in PATHS}
    for group, name, x in zip(GROUPS, NAMES, samples, strict=True):
        check()
        try:
            pair, stats = fit_pair(x, _stack(w, group), rank=rank, check=check)
        except Unsupported as exc:
            record[name] = exc.stats
            raise
        copies = {}
        for arm in ARMS:
            l, r = pair[arm]
            if (l.shape != (sum(len(w[k]) for k in group), rank)
                    or r.shape != (rank, x.shape[1])):
                raise ValueError("factor shape mismatch")
            copies[arm, "fp32"] = l, r
            copies[arm, "bf16"] = _store(l), _store(r)
        record[name] = dict(stats, errors=errors(group, w, x, copies))
        for key in PATHS:
            paths[key].append(copies[key])
        check()
    return {key: tuple(values) for key, values in paths.items()}


def factor_bytes(paths):
    """Charge both physical BF16 factors in one arm, independent of diagnostics."""
    sizes = []
    if set(paths) != set(PATHS):
        raise ValueError("incomplete paired execution")
    for arm in ARMS:
        pairs = paths[arm, "bf16"]
        if len(pairs) != len(GROUPS):
            raise ValueError("missing factor group")
        total = 0
        for left, right in pairs:
            for a in (left, right):
                if isinstance(a, np.ndarray):
                    total += 2 * a.size
                else:
                    import torch
                    if (a.dtype != torch.bfloat16 or not a.is_contiguous()
                            or a.untyped_storage().nbytes() != a.nbytes):
                        raise ValueError("unexpected physical factor storage")
                    total += a.nbytes
        sizes.append(total)
    if sizes[0] != sizes[1]:
        raise ValueError("unequal physical storage")
    return sizes[0]


def keep_norms(w):
    return {k: w[k] for k in (PRE, POST, QN, KN)}
