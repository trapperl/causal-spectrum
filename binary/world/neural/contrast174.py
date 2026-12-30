"""When does an empirical distinction justify another JEPA prediction direction?"""
import numpy as np


def contrast(member, known, source, fold, error):
    """Fit one centered bit on fold 0. Validate the same correction twice.

    Minimize mean squared directional residual over supported windows, then
    recordings. The two classes must have at least four distinct sources each
    on EVERY fold. Unknown inputs never count as negative. Every source has
    unit total weight, even if support is much denser for one recording.
    """
    if not known.any():
        return None
    cell = 2*fold + member
    support = np.unique(6*source[known]+cell[known]) % 6
    if np.bincount(support, minlength=6).min() < 4:
        return None
    weights = np.zeros((6, len(source)), np.float64)
    weights[cell[known], np.flatnonzero(known)] = 1/np.bincount(source[known])[source[known]]
    mass = weights.sum(1, dtype=np.float64).reshape(3, 2)
    sums = (weights @ error).reshape(3, 2, -1)
    means = sums[0] / mass[0, :, None]
    pooled = sums[0].sum(0) / mass[0].sum()
    # Error is normalized target minus normalized prediction. Compare the
    # fitted class means to the pooled predictor via the difference of SSEs.
    # No labels, monitor rows or future inputs go into the readout at use.
    gain = (2*(sums * (means-pooled)).sum(-1) -
            mass*((means**2).sum(-1)-(pooled**2).sum())).sum(1)/mass.sum(1)
    if not np.isfinite(gain).all():
        raise ValueError('invalid directional residuals')
    if min(gain) <= 1e-8:
        return None
    return float(min(gain[1:])), float(mass[0, 1]/mass[0].sum())
