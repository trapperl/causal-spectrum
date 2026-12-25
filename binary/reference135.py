"""135. Independent replay of the concentration flag and the spatial vote."""
from math import comb

import numpy as np


# Signed shortest displacement between any two coordinates on one axis.
_AXIS = np.arange(24, dtype=np.int16)
_DELTA = (_AXIS[:, None]-_AXIS[None, :]+12) % 24-12
_SQUARED = _DELTA**2


def _inputs(paired, minority):
    paired, minority = np.asarray(paired), np.asarray(minority)
    if (paired.ndim != 3 or paired.shape[1:] != (24, 24) or minority.shape != paired.shape
            or paired.dtype != bool or minority.dtype != bool or (minority & ~paired).any()):
        raise ValueError('Expected Boolean 24 by 24 masks with minority inside paired')
    return paired, minority


def geometry(paired, minority):
    """Construct the witness graph directly and sum edge counts over all m-subsets."""
    paired, minority = _inputs(paired, minority)
    out = {name: np.empty(len(paired), np.int64) for name in ('edges', 'wedges', 'hits')}
    out['clustered'] = np.empty(len(paired), bool)
    for i, mask in enumerate(paired):
        y, x = np.nonzero(mask)
        marked = minority[i, y, x]
        w, m = len(y), int(marked.sum())
        dy = np.abs(_DELTA[y[:, None], y])
        dx = np.abs(_DELTA[x[:, None], x])
        graph = np.maximum(dy, dx) <= 3
        np.fill_diagonal(graph, False)
        degrees = graph.sum(1)
        edges = int(degrees.sum())//2
        wedges = int((degrees*(degrees-1)).sum())//2
        hits = int(graph[marked][:, marked].sum())//2

        # Each fixed set of k vertices occurs in C(w-k,m-k) subsets.
        # Squaring a subset's edge count contributes single edges and twice
        # each unordered edge pair, which spans three or four vertices.
        n = comb(w, m)
        c2, c3, c4 = (comb(w-k, m-k) if m >= k else 0 for k in (2, 3, 4))
        total = edges*c2
        squares = total+2*(wedges*c3+(comb(edges, 2)-wedges)*c4)
        above = n*hits-total
        out['edges'][i], out['wedges'][i], out['hits'][i] = edges, wedges, hits
        out['clustered'][i] = above > 0 and above**2 > 9*(n*squares-total**2)
    return out


def vote(paired, minority):
    """Sort all squared distances at each site and include ties at rank three."""
    paired, minority = _inputs(paired, minority)
    out = np.empty_like(paired)
    for i, mask in enumerate(paired):
        y, x = np.nonzero(mask)
        if len(y) < 3:
            raise ValueError('Three witnesses required')
        d2 = _SQUARED[:, y][:, None, :]+_SQUARED[:, x][None, :, :]
        boundary = np.sort(d2, axis=2)[:, :, 2:3]
        near = d2 <= boundary
        marked = minority[i, y, x]
        out[i] = near[:, :, marked].sum(2) > near[:, :, ~marked].sum(2)
    return out


def vicinity(minority):
    """Chebyshev radius three via coordinate differences, including the center."""
    result = np.zeros_like(minority)
    for i, mask in enumerate(minority):
        y, x = np.nonzero(mask)
        dy = np.abs(_DELTA[:, y]) <= 3
        dx = np.abs(_DELTA[:, x]) <= 3
        result[i] = np.any(dy[:, None, :] & dx[None, :, :], axis=-1)
    return result
