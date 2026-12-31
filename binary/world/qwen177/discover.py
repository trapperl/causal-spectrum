"""Residual contrast proposals for 177. Only a forecast test can admit one.

W selects a small neighborhood for each active coordinate. Factorization is
exact for the observed sign relation on that panel. Missing combinations on
a sample need not be impossible, and dependencies outside a panel can escape.
"""

import numpy as np


def _walk(m, rows=128):
    """Yield matching row blocks of W and W.T on nonempty rows and columns."""
    dr, dc = m.sum(axis=1), m.sum(axis=0)
    if not (np.isfinite(dr).all() and np.isfinite(dc).all()):
        raise ValueError("invalid profile mass")
    for start in range(0, len(m), rows):
        stop = start + rows
        # K = M D_c^-1 M.T is symmetric. Only form rows x width at once.
        k = (m[start:stop] / dc) @ m.T
        yield start, k / dr[start:stop, None], k / dr


def _blocks(panel):
    """Finest Cartesian factors of a nonempty panel with up to four bits."""
    n = panel.shape[1]
    bits = [1 << j for j in range(n)]
    observed = set(map(int, np.unique(panel @ np.array(bits, dtype=np.uint8))))
    factors = bits.copy()
    while True:
        projections = [{x & f for x in observed} for f in factors]
        # Find an absent combination built from individually observed parts.
        for word in range(1 << n):
            if word not in observed and all(
                    (word & f) in support for f, support in zip(factors, projections)):
                break
        else:
            return [tuple(j for j, b in enumerate(bits) if f & b) for f in factors]

        # Drop each coordinate whose deletion still leaves no supporting row.
        # Every factor hit by this minimal obstruction must be joined.
        mask = (1 << n) - 1
        for b in bits:
            smaller = mask ^ b
            if all((word ^ x) & smaller for x in observed):
                mask = smaller
        joined = sum(f for f in factors if f & mask)
        factors = [f for f in factors if not f & mask] + [joined]


def contrasts(profiles, signs):
    """Return disjoint (drop, keep) indices. Inputs are nonnegative channel
    by context masses and a Boolean position by channel matrix, calibration
    only. An inactive channel or an empty context supplies no evidence.
    Each coordinate tests up to three positive neighbors by geometric mean
    of both walk directions. Prefer fewer sign disagreements, then stronger
    affinity and lower indices. Preserve the higher-mass coordinate.
    """
    m, signs = np.asarray(profiles, dtype=np.float64), np.asarray(signs)
    if (m.ndim != 2 or signs.ndim != 2 or signs.dtype != np.bool_ or
            not len(signs) or signs.shape[1] != len(m) or
            not np.isfinite(m).all() or (m < 0).any()):
        raise ValueError("invalid residual observations")
    active = np.flatnonzero(m.any(axis=1))
    if len(active) < 2:
        return []
    m = m[np.ix_(active, m.any(axis=0))]
    mass = m.sum(axis=1)
    candidates = []
    for start, forward, reverse in _walk(m):
        affinity = np.sqrt(forward * reverse)
        for i, row in enumerate(affinity, start):
            row[i] = 0
            panel, scores = [i], [0.]
            for _ in range(3):
                j = int(row.argmax())  # lowest index breaks ties
                if row[j] == 0:
                    break
                panel.append(j)
                scores.append(float(row[j]))
                row[j] = 0
            if len(panel) < 2:
                continue
            values = signs[:, active[panel]]
            block = next(b for b in _blocks(values) if 0 in b)
            for index in block[1:]:
                j = panel[index]
                disagreements = np.count_nonzero(values[:, 0] != values[:, index])
                candidates.append((disagreements, -scores[index], min(i, j), max(i, j)))

    selected, used = [], set()
    for _, _, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        used.update((i, j))
        keep, drop = (i, j) if mass[i] >= mass[j] else (j, i)
        selected.append((int(active[drop]), int(active[keep])))
    return selected
