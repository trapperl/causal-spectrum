"""116. Rank uncertain sites by spatial interpolation on the 48 x 48 torus.

The prior is that neighboring sites tend to share a material. No score,
even one of magnitude one, proves a choice on an ambiguous site.
"""
from itertools import combinations

import numpy as np


_GRID = np.arange(48*48).reshape(48, 48)
_NEIGHBORS = np.stack([np.roll(_GRID, step, axis).ravel()
                       for axis in (0, 1) for step in (-1, 1)], axis=1)


def _harmonic(sites, boundary):
    """Solve (degree - adjacency) f = sum of adjacent boundary signs.

    Boundary values are -1 and +1. Exclude sites outside this pair from
    both the degree and the neighbor sum. Zero-start conjugate gradients
    leaves every component without a fixed neighbor at zero throughout.
    """
    n = len(sites)
    index = np.full(_GRID.size, -1, int)
    index[sites] = np.arange(n)
    neighbors = _NEIGHBORS[sites]
    local = index[neighbors]
    edge, slot = np.nonzero(local >= 0)
    other = local[edge, slot]
    anchor = boundary[neighbors]
    degree = ((local >= 0) | (anchor != 0)).sum(1)
    rhs = anchor.sum(1)

    def apply(v):
        return degree*v - np.bincount(edge, weights=v[other], minlength=n)

    score = np.zeros(n)
    residual = rhs.copy()
    direction = residual.copy()
    norm2 = np.sum(residual**2)
    for _ in range(2*n):
        if norm2 <= 1e-24:
            break
        product = apply(direction)
        step = norm2 / np.sum(direction*product)
        score += step*direction
        residual -= step*product
        updated = np.sum(residual**2)
        direction = residual + (updated/norm2)*direction
        norm2 = updated
    if np.max(np.abs(apply(score)-rhs)) > 1e-10:
        raise ArithmeticError('Harmonic extension did not converge')
    return np.round(np.clip(score, -1, 1), 10)


def estimate(labels):
    """Return option indices and absolute signed margins for all sites.

    Columns list the two options, repeated on fixed sites. Each pair uses
    only its own unknowns and fixed neighbors of either candidate material.
    Ties after rounding to ten decimals select the first option. Margins
    measure local agreement under this prior, not calibrated probabilities.
    """
    labels = np.asarray(labels)
    if (labels.shape != (_GRID.size, 2) or labels.dtype.kind not in 'iu'
            or labels.min() < 0 or labels.max() > 2):
        raise ValueError('Expected two label indices in 0..2 at each of 48x48 sites')
    a, b = labels.T
    fixed = a == b
    choice = np.zeros(len(a), int)
    confidence = np.ones(len(a))
    for left, right in combinations(range(3), 2):
        sites = np.flatnonzero(((a == left) & (b == right)) | ((a == right) & (b == left)))
        if not len(sites):
            continue
        boundary = np.zeros(len(a))
        boundary[fixed & (a == left)] = -1
        boundary[fixed & (a == right)] = 1
        score = _harmonic(sites, boundary)
        choice[sites] = np.where(b[sites] == right, score, -score) > 0
        confidence[sites] = abs(score)
    return choice, confidence
