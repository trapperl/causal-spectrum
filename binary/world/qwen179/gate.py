"""A per-prefix readout resolution for comparing deployed BF16 forecasts.

A one-logit perturbation is a yardstick, not a diagnosis of what changed.
No tolerance comes from the candidate. Retain the 178 comparison separately.
"""
import numpy as np

from ..qwen177.evidence import _chunks, _log_probs, _matrix, scores
from ..qwen178.gate import Gate as LayoutGate, _distances

TOP = 8


def _bf16(x, shape=None):
    """Require actual finite BF16 values, usually promoted to FP32 on CPU."""
    _matrix(x, shape)
    for s in _chunks(len(x)):
        with np.errstate(over="ignore"):
            f = x[s].astype(np.float32, copy=False)
        if (np.any(f.view(np.uint32) & 0xffff) or
                (x.dtype.itemsize > 4 and not np.array_equal(f, x[s]))):
            raise ValueError("expected BF16 readout")
    return x


def _neighbours(z):
    """Adjacent finite BF16 values, repeating the endpoint on a missing side."""
    mantissa, exponent = np.frexp(np.abs(z))
    # Eight significant bits. The step toward zero halves at a power
    # of two, but never gets smaller than the subnormal quantum.
    power = np.where(z == 0, -133, exponent - 8)
    outward = np.exp2(np.maximum(power, -133).astype(np.float64))
    inward = np.exp2(np.maximum(power - (mantissa == .5), -133).astype(np.float64))
    largest = 255. * 2**120
    return (np.maximum(z - np.where(z < 0, outward, inward), -largest),
            np.minimum(z + np.where(z < 0, inward, outward), largest))


def _rounding(x):
    """Largest TV from changing ONE of the top logits by one BF16 step."""
    n, width = x.shape
    radius = np.zeros(n)
    if width == 1:
        return radius
    k = min(width, TOP)
    rows = np.arange(n)
    for s in _chunks(n):
        z = x[s].astype(np.float64)
        r = rows[:len(z)]
        top = np.argpartition(z, width-k, axis=1)[:, -k:]
        base = np.exp(_log_probs(z))
        for j in top.T:
            original = z[r, j]
            z[r, j] = -np.inf
            # Log odds of this token vs all the others. Keep the offset
            # separate so subtracting two large tied logits is accurate.
            peak = z.max(axis=1)
            rest = np.log(np.exp(z - peak[:, None]).sum(axis=1))
            a = original - peak - rest
            for changed in _neighbours(original):
                b = changed - peak - rest
                # Only this probability moves against the others. Compute
                # |sigmoid(b)-sigmoid(a)| without cancellation or exp(+huge).
                scale = np.exp(-np.logaddexp(0, -np.maximum(a, b))
                               - np.logaddexp(0, np.minimum(a, b)))
                exact = scale * -np.expm1(-np.abs(changed - original))
                # Include the same full-vector FP64 reduction used by audit.
                # Its last bits can exceed the analytic one-step value.
                z[r, j] = changed
                measured = .5 * np.abs(base - np.exp(_log_probs(z))).sum(axis=1)
                radius[s] = np.maximum(radius[s], np.maximum(exact, measured))
            z[r, j] = original
    return radius


class Gate(LayoutGate):
    """Per-history maximum of layout TV and the original readout resolution."""

    def __init__(self, base, repeats):
        super().__init__(_bf16(base), (_bf16(x, base.shape) for x in repeats))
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
        """Report both decisions, returning only the 179 private conflict mask."""
        _bf16(logits, self._base.shape)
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
