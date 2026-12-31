"""Compare original and edited FP32 vocabulary reads on identical prefixes."""
import numpy as np

from ..qwen177.evidence import _chunks, _log_probs, _matrix, scores
from ..qwen178.gate import Gate as LayoutGate, _distances

TOP = 8


def _fp32(x, shape=None):
    _matrix(x, shape)
    if x.dtype != np.float32:
        raise ValueError("expected FP32 vocabulary logits")
    return x


def _neighbours(values):
    """Exactly one finite FP32 step. A missing side repeats its endpoint."""
    limit = np.finfo(np.float32).max
    with np.errstate(under="ignore"):
        return tuple(np.nextafter(values, end, dtype=np.float32).astype(np.float64)
                     for end in (-limit, limit))


def _rounding(x):
    """Largest TV from one adjacent FP32 value at one of a site's top logits."""
    n, width = x.shape
    radius = np.zeros(n)
    if width == 1:
        return radius
    k = min(width, TOP)
    for s in _chunks(n):
        z = x[s].astype(np.float64)
        r = np.arange(len(z))
        # Break cutoff ties by original vocabulary order, like argmax.
        top = np.argsort(-x[s], axis=1, kind="stable")[:, :k]
        base = np.exp(_log_probs(z))
        for j in top.T:
            original = x[s][r, j]
            z[r, j] = -np.inf
            # Log odds vs all other tokens. Subtract the common maximum
            # before their log sum to handle ties even at the FP32 limits.
            peak = z.max(axis=1)
            rest = np.log(np.exp(z - peak[:, None]).sum(axis=1))
            a = original - peak - rest
            for changed in _neighbours(original):
                b = changed - peak - rest
                # Exactly one token moves against the remainder, so its
                # probability change equals TV. Use expm1 for tiny steps.
                scale = np.exp(-np.logaddexp(0, -np.maximum(a, b))
                               - np.logaddexp(0, np.minimum(a, b)))
                exact = scale * -np.expm1(-np.abs(changed - original))
                # Also include the deployed comparison's FP64 reduction so
                # its final bits cannot veto this same one-step change.
                z[r, j] = changed
                measured = .5 * np.abs(base - np.exp(_log_probs(z))).sum(axis=1)
                radius[s] = np.maximum(radius[s], np.maximum(exact, measured))
            z[r, j] = original
    return radius


class Gate(LayoutGate):
    """Freeze both layout-only and FP32 one-step limits from the original."""

    def __init__(self, base, repeats):
        super().__init__(_fp32(base), (_fp32(x, base.shape) for x in repeats))
        rounding = _rounding(self._base)
        self._limit = np.maximum(self._tv, rounding)
        for key in ("tv_limit_mean", "tv_limit_max", "tv_zero_limits"):
            self._summary["strict_" + key] = self._summary[key]
        self._summary.update(
            rounding_top=min(TOP, base.shape[1]),
            rounding_tv_mean=float(rounding.mean()), rounding_tv_max=float(rounding.max()),
            rounding_raised_limits=int((rounding > self._tv).sum()),
            tv_limit_mean=float(self._limit.mean()), tv_limit_max=float(self._limit.max()),
            tv_zero_limits=int((self._limit == 0).sum()),
        )
        for key, limits in (("strict_tv_limit", self._tv), ("rounding_tv", rounding),
                            ("tv_limit", self._limit)):
            values = np.percentile(limits, [0, 50, 90, 99], method="linear")
            for name, v in zip(("min", "median", "p90", "p99"), values):
                self._summary[key + "_" + name] = float(v)

    def audit(self, logits, targets):
        """Return public counts and a private location mask for conflicts."""
        _fp32(logits, self._base.shape)
        stats = scores(self._base, logits, targets)
        unseen = (self._winners != logits.argmax(axis=1)).all(axis=0)
        coord = unseen.copy()
        tv = np.empty(len(logits), dtype=np.float64)
        unequal = np.empty(len(logits), dtype=bool)
        for s in _chunks(len(logits)):
            delta, tv[s], _ = _distances(self._base[s], logits[s], self._winners[0, s], False)
            unequal[s] = (delta != 0).any(axis=1)
            coord[s] |= (delta > self._coord[s]).any(axis=1)
        strict = unseen | (tv > self._tv)
        veto = unseen | (tv > self._limit)
        stats.update(tv_mean=float(tv.mean()), tv_max=float(tv.max()),
                     exact_logodds_vetoes=int(unequal.sum()), coord_vetoes=int(coord.sum()),
                     tv_vetoes=int(veto.sum()), unseen_winners=int(unseen.sum()),
                     max_excess_tv=float(np.maximum(0., tv-self._limit).max()),
                     strict_tv_vetoes=int(strict.sum()),
                     strict_max_excess_tv=float(np.maximum(0., tv-self._tv).max()),
                     rounding_rescues=int((strict & ~veto).sum()))
        return stats, veto


def comparison(base, logits, targets):
    """Direct error against a specified reference, independent of admission."""
    stats = scores(base, logits, targets)
    tv = np.empty(len(base), dtype=np.float64)
    for s in _chunks(len(base)):
        tv[s] = .5 * np.abs(np.exp(_log_probs(base[s])) - np.exp(_log_probs(logits[s]))).sum(axis=1)
    stats.update(tv_mean=float(tv.mean()), tv_max=float(tv.max()))
    return stats


def split_metrics(base, logits, targets):
    """Separate prediction errors on discovery and untouched confirmation sites."""
    _fp32(base)
    _fp32(logits, base.shape)
    labels = np.asarray(targets)
    if len(base) % 2 or labels.shape != (len(base),):
        raise ValueError("expected two equal halves with one target per prefix")
    result = {}
    half = len(base)//2
    for key, part in (("fit_", slice(None, half)), ("confirm_", slice(half, None))):
        stats = comparison(base[part], logits[part], labels[part])
        result.update({key + k: v for k, v in stats.items()})
    return result
