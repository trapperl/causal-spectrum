"""135. Test spatial concentration of exceptions on the observed paired sites."""
from math import perm

import numpy as np


def _degrees(mask):
    # A separable 7 by 7 box on the torus. Exclude the center. Degree <= 48.
    degree = mask.astype(np.int16)
    for axis in (1, 2):
        degree = sum(np.roll(degree, d, axis) for d in range(-3, 4))
    return (degree-mask)*mask


def _moments(w, m, edges, wedges):
    """Return D, D E[A], D E[A²] under a uniform m-subset of w vertices."""
    # Python integers also cover squared moments on a fully observed torus.
    w, m, edges, wedges = map(int, (w, m, edges, wedges))
    den = perm(w, min(4, w))

    def scaled(k):
        # D times the chance that k specified vertices are all selected.
        return den*perm(m, k)//perm(w, k) if w >= k else 0

    first = edges*scaled(2)
    # In A², ordered pairs of distinct edges use either 3 or 4 vertices.
    shared = 2*wedges
    disjoint = edges*(edges-1)-shared
    second = first+shared*scaled(3)+disjoint*scaled(4)
    return den, first, second


def _clustered(w, m, edges, wedges, hits):
    den, first, second = _moments(w, m, edges, wedges)
    delta = int(hits)*den-first
    return delta > 0 and delta*delta > 9*(den*second-first*first)


def statistics(paired, minority):
    """Count undirected pairs at toroidal Chebyshev distance 1 through 3.

    The flag tests whether minority pairs exceed the conditional mean by
    strictly more than three standard deviations. It is a routing heuristic.
    """
    paired, minority = np.asarray(paired), np.asarray(minority)
    if (paired.ndim != 3 or paired.shape[1:] != (24, 24) or minority.shape != paired.shape
            or paired.dtype != np.bool_ or minority.dtype != np.bool_ or (minority & ~paired).any()):
        raise ValueError('Expected Boolean [batch, 24, 24] masks with minority inside paired')

    def total(x):
        return x.sum((1, 2), dtype=np.int64)

    degree = _degrees(paired)
    edges = total(degree)//2
    wedges = total(degree*(degree-1))//2
    hits = total(_degrees(minority))//2
    rows = zip(total(paired), total(minority), edges, wedges, hits, strict=True)
    clustered = np.fromiter((_clustered(*row) for row in rows), dtype=bool, count=len(paired))
    return dict(edges=edges, wedges=wedges, hits=hits, clustered=clustered)
