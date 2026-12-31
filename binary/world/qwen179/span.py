"""Discovery-only lower bounds for linear read repair at each cut.

The target T is the lost read on the original discovery histories. For a
set of surviving columns S we report ||(I - P_S) T||_F / ||T||_F, defined
as zero for T = 0. This best linear fit does not include ridge, BF16,
upstream edits, or any predictions on unobserved histories.
"""

import numpy as np


def _indices(ids, width):
    a = np.asarray(ids)
    if (a.ndim != 1 or (a.size and a.dtype.kind not in "iu")
            or np.any(a < 0) or np.any(a >= width) or np.unique(a).size != a.size):
        raise ValueError("bad span column set")
    return a.astype(np.intp, copy=False)


def _space(rows, columns):
    """Basis of rows, or its orthogonal complement if cheaper to apply."""
    # Rows are normalized activation columns, possibly compressed by QR.
    # Use the original matrix dimensions in the usual FP64 SVD cutoff.
    n = rows.shape[1]
    if not columns:
        return 0, rows, False
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * max(n, columns) * np.finfo(float).eps))
    if len(vt) == n and n - rank < rank:
        return rank, vt[rank:], True
    return rank, vt[:rank], False


def _relative(space, target, norm):
    rank, basis, complement = space
    if not norm or rank == len(target):
        return 0.
    if not rank:
        return 1.
    # Avoid subtracting nearly equal squared norms for a near-exact fit.
    residual = basis @ target
    if not complement:
        residual = target - basis.T @ residual
    ratio = float(np.linalg.norm(residual) / norm)
    if not np.isfinite(ratio):
        raise FloatingPointError("nonfinite span residual")
    return min(1., ratio)


class Span:
    """Compare the old fixed, current and unrestricted survivor spans.

    Supply the same channel order used by the fitter. Descending cuts let
    us append newly available columns to the previous thin QR factor. If
    X_S.T = Q R, stacking R with new rows preserves all singular values
    and right singular subspaces of the expanded matrix up to roundoff.
    The retained factor has at most sites x sites entries. Never form a
    channels x channels matrix or square the condition number via a Gram.
    """

    def __init__(self, x, order, pinned):
        x = np.asarray(x)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("bad span activations")
        width = x.shape[1]
        order = _indices(order, width)
        if len(order) != width:
            raise ValueError("incomplete span order")
        self._pos = np.argsort(order)
        self._rows = x.T[order].astype(np.float64, copy=False)
        # Unit scaling preserves each nonzero direction and keeps one large
        # activation from setting the numerical rank of unrelated channels.
        lengths = np.linalg.norm(self._rows, axis=1)
        self._rows /= np.where(lengths > 0, lengths, 1.)[:, None]
        pin = self._pos[_indices(pinned, width)]
        self._first = int(pin.min(initial=width))
        self._pinned = _space(self._rows[pin], len(pin))
        self._cut = width
        self._r = self._rows[:0]

    def measure(self, cut, ids, target):
        width, n = self._rows.shape
        current = self._pos[_indices(ids, width)]
        if (isinstance(cut, bool) or not isinstance(cut, (int, np.integer))
                or not 0 < cut < width or cut > self._first or np.any(current < cut)):
            raise ValueError("invalid cut or removed span column")
        target = np.asarray(target, dtype=np.float64)
        if (target.ndim != 2 or len(target) != n or not target.size
                or not np.isfinite(target).all()):
            raise ValueError("bad span target")
        if cut != self._cut:
            rows = self._rows[cut:]
            if cut < self._cut < width:
                rows = np.vstack((self._r, self._rows[cut:self._cut]))
            self._r = np.linalg.qr(rows, mode="r")
            self._all = _space(self._r, width - int(cut))
            self._cut = int(cut)
        norm = np.linalg.norm(target)
        out = {}
        for name, space in (("pinned", self._pinned),
                            ("current", _space(self._rows[current], len(current))),
                            ("all", self._all)):
            out[name + "_rank"] = space[0]
            out[name + "_residual"] = _relative(space, target, norm)
        return out
