"""Index observed signed proportionality once, then look up each cut separately."""
import numpy as np


def signed_groups(x):
    """Group columns of a sites-by-channels table. Silent columns get -1.

    For W's positive/negative split, equality after L1 normalization (possibly
    swapping signs) is equivalent to equality after division by a signed pivot.
    The first largest-magnitude site gives a common pivot for either sign.
    These groups certify the observed activations only.
    """
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError("expected a finite activation matrix")
    if x.dtype != np.float32:
        with np.errstate(over="ignore"):
            cast = x.astype(np.float32)
        if not np.array_equal(cast, x):
            raise ValueError("expected float32 activations")
        x = cast

    groups = np.full(x.shape[1], -1, dtype=np.intp)
    keys = {}
    for start in range(0, len(groups), 1024):
        rows = x[:, start:start+1024].T.astype(np.float64, order="C")
        p = np.abs(rows).argmax(axis=1)
        pivot = rows[np.arange(len(rows)), p]
        live = np.flatnonzero(pivot)
        rows /= np.where(pivot != 0, pivot, 1.)[:, None]
        rows[rows == 0] = 0.  # Canonicalize negative zero for the byte key.
        for i in live:
            j = start + i
            groups[j] = keys.setdefault(rows[i].tobytes(), j)

        # Verify every duplicate against its leader without a rounded ratio.
        # Products of two finite float32 values are exact in float64, including
        # products of subnormals. No channel-by-channel matrix is needed.
        ids = start + live
        dup = live[groups[ids] != ids]
        if len(dup):
            a = start + dup
            b = groups[a]
            left = x[:, a].astype(np.float64) * x[p[dup], b]
            right = x[:, b].astype(np.float64) * pivot[dup]
            if not np.array_equal(left, right):
                raise ArithmeticError("normalized key failed signed proportionality")
    return groups


def exact_pairs(x, groups, removed, survivors, energy):
    """Return donor IDs, retained IDs and donor/retained ratios in donor order.

    Use groups from signed_groups(x). Each cut gets its own highest-energy
    survivor per group, breaking ties by original channel index.
    """
    removed = np.asarray(removed, dtype=np.intp)
    survivors = np.asarray(survivors, dtype=np.intp)
    energy = np.asarray(energy, dtype=np.float64)
    n = x.shape[1]
    if (groups.shape != (n,) or energy.shape != (n,) or not np.isfinite(energy).all()
            or removed.ndim != 1 or survivors.ndim != 1
            or any(np.any((a < 0) | (a >= n)) for a in (removed, survivors))):
        raise ValueError("invalid cut or energy")

    # Slot -1 is reserved for silence. A sentinel n means no survivor.
    peak = np.full(n + 1, -np.inf)
    best = np.full(n + 1, n, dtype=np.intp)
    g = groups[survivors]
    np.maximum.at(peak, g, energy[survivors])
    winners = survivors[(g >= 0) & (energy[survivors] == peak[g])]
    np.minimum.at(best, groups[winners], winners)
    keep = best[groups[removed]]
    matched = keep != n
    donors, retained = removed[matched], keep[matched]
    pivot = np.abs(x[:, donors]).argmax(axis=0)
    ratio = x[pivot, donors].astype(np.float64) / x[pivot, retained]
    return donors, retained, ratio
