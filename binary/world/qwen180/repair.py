"""Screen actual low-precision read writes before checking end-to-end forecasts."""
import numpy as np

from ..qwen177.search import _array
from ..qwen177.structure import take
from ..qwen179.fit import _signal, fit as propose
from .contexts import SUPPORT, SCREEN

RIDGE = .25
ANCHORS = 64
GROUPS = 4


def split_auxiliary(activations):
    """The first 32 independent starts augment training. The last 16 screen."""
    if len(activations) != len(SUPPORT) + len(SCREEN):
        raise ValueError("incomplete auxiliary contexts")
    flat = _array(activations).reshape(-1, activations.shape[-1])
    return np.split(flat, [len(SUPPORT)*activations.shape[1]])


def _stored(weight, columns):
    """Cast exactly as in the physical edit, including any BF16 underflow."""
    if isinstance(weight, np.ndarray):
        return columns.astype(weight.dtype, copy=False).astype(np.float32, copy=False)
    import torch
    return _array(torch.as_tensor(columns, device=weight.device, dtype=weight.dtype))


def _losses(target, pred, groups):
    diff = np.subtract(target, pred, dtype=np.float64).reshape(groups, -1)
    return np.einsum("ij,ij->i", diff, diff)


def screen_read(weight, ids, original, proposed, check_x, target, groups=GROUPS):
    """A scalar shrinkage proposal and a grouped test in the actual storage dtype.

    For screen target T and raw correction C, the minimizer of ||T-aC||²
    on [0,1] is clip(<C,T>/<C,C>,0,1). Discrete BF16 writes are nonlinear
    in a. Compare post-cast errors and always include the zero correction.
    """
    if (type(groups) is not int or groups < 1 or target.ndim != 2 or not target.size or len(target) % groups
            or check_x.shape != (len(target), len(ids))
            or original.shape != proposed.shape or original.shape != (target.shape[1], len(ids))
            or not all(np.isfinite(v).all() for v in (target, original, proposed, check_x))):
        raise ValueError("invalid transfer screen")
    delta = proposed.astype(np.float64) - original
    raw = check_x @ delta.T
    power = float(np.einsum("ij,ij->", raw, raw))
    dot = float(np.einsum("ij,ij->", raw, target))
    optimum = float(np.clip(dot/power, 0., 1.)) if power else 0.
    baseline = _losses(target, 0., groups)
    best = float(baseline.sum())
    keep = (ids[:0], original[:, :0])
    scale, admitted = 0., baseline
    for value in sorted({1., optimum, .5*optimum} - {0.}):
        write = _stored(weight, (original + value*delta).astype(np.float32))
        if not np.isfinite(write).all():
            raise FloatingPointError("nonfinite stored correction")
        diff = write.astype(np.float64) - original
        errors = _losses(target, check_x @ diff.T, groups)
        total = float(errors.sum())
        if value == 1.:
            unscaled = total
        if total < best and np.all(errors <= baseline):
            scale, best, admitted = value, total, errors
            active = np.any(diff != 0, axis=0)
            keep = ids[active], np.ascontiguousarray(write[:, active])

    def rate(errors):
        return float(np.sqrt(errors/baseline.sum())) if baseline.sum() else None

    return keep, dict(scale=scale, optimum=optimum, fallback=int(scale == 0),
                      unscaled_error=rate(unscaled), screen_error=rate(best),
                      improved_groups=int((admitted < baseline).sum()),
                      worse_groups=int((admitted > baseline).sum()), retained=len(keep[0]))


def transfer(x, weight, order, k, edit):
    """Independent relative error of the stored edit. Zero signals have no ratio."""
    ids, read = edit
    target = _signal(x, weight, order[:k])
    base = float(_losses(target, 0., 1)[0])
    delta = _stored(weight, read).astype(np.float64) - _array(take(weight, 1, ids))
    err = float(_losses(target, x[:, ids] @ delta.T, 1)[0])
    return dict(transfer_error=float(np.sqrt(err/base)) if base else None,
                zero_target_absolute_error=None if base else float(np.sqrt(err)))


def fit(x, weight, energy, order, cuts, extra, *, confirmation=None):
    """Freeze edits using discovery and auxiliary data alone, then audit."""
    support, check = extra
    if (not len(support) or not len(check) or len(check) % GROUPS
            or x.shape[1:] != support.shape[1:] or x.shape[1:] != check.shape[1:]):
        raise ValueError("invalid support or screen split")
    augmented = np.vstack((x, support))
    raw, stats = propose(augmented, weight, energy, order, cuts, count=ANCHORS,
                         ridge=RIDGE, spans=False)
    chosen = {}
    for k, (ids, read) in raw.items():
        target = _signal(check, weight, order[:k])
        original = _array(take(weight, 1, ids))
        chosen[k], diagnostics = screen_read(weight, ids, original, read, check[:, ids], target)
        stats[str(k)].update(diagnostics)
    if confirmation is not None:
        for k, edit in chosen.items():
            stats[str(k)].update(transfer(confirmation, weight, order, k, edit))
    return chosen, stats
