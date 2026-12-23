"""060. Infer geometry dependence of an anonymous matrix of fitted coefficients."""
from itertools import combinations

import numpy as np

from free_fit import Law, SIZE


def _lengths(x, shape):
    x = np.asarray(x, float)
    if x.shape != shape or not np.isfinite(x).all() or (x <= 0.).any():
        raise ValueError('Expected positive finite pairs of measurements')
    return x


class Scaling:
    """A sparse bank of signed powers and matched affine alternatives."""

    def __init__(self, center, index, factor, terms):
        self.center = _lengths(center, (2,))
        self.index, self.factor = index, factor
        self.terms = terms
        self.powers = np.full((SIZE, 2, 2), np.nan)
        for j, k, pieces, _ in terms:
            if len(pieces) == 1:
                self.powers[j, k] = pieces[0][1:]

    def predict(self, lengths):
        x = np.log(_lengths(lengths, (2,))/self.center)
        weights = np.zeros((SIZE, 2))
        for j, k, pieces, _ in self.terms:
            weights[j, k] = sum(c*np.exp(a*x[0]+b*x[1]) for c, a, b in pieces)
        return Law(weights, self.index, self.factor)

    def linear(self, lengths):
        x = _lengths(lengths, (2,))/self.center-1.
        weights = np.zeros((SIZE, 2))
        for j, k, _, (c, a, b) in self.terms:
            weights[j, k] = c+a*x[0]+b*x[1]
        return Law(weights, self.index, self.factor)

    def export(self):
        return dict(center=self.center.tolist(), index=self.index, factor=self.factor,
                    terms=self.terms)


def _single(x, y, triples, inv):
    """Robust log regression. Seed with a least-median fit through three observations."""
    sign = np.sign(np.median(y))
    valid = sign*y > 0.
    use = valid[triples].all(1)
    if valid.sum() < max(5, len(y)//2+1) or not use.any():
        return None
    z = np.log(np.where(valid, abs(y), 1.))
    candidates = (inv[use]@z[triples[use], None])[..., 0]
    err = abs(candidates@x[valid].T-z[valid])
    beta = candidates[np.median(err, axis=1).argmin()]
    for _ in range(3):
        residual = abs(x@beta-z)
        keep = valid & (residual <= max(1.e-8, 5.*np.median(residual[valid])))
        if keep.sum() < 5 or np.linalg.matrix_rank(x[keep]) < 3:
            return None
        beta = np.linalg.lstsq(x[keep], z[keep], rcond=None)[0]
    if np.max(abs(beta[1:])) > 12.:
        return None
    # Preserve genuine curvature for model comparison. The tighter clipping
    # above is used only to estimate the single-power candidate.
    compare = valid & (abs(x@beta-z) <= max(.10, 5.*np.median(residual[valid])))
    return compare, [float(sign*np.exp(beta[0])), *beta[1:].tolist()]


def _mixture(x, y, piece, basis):
    """Allow two learned scalings to combine when they explain systematic curvature."""
    amplitude, a, b = piece
    residual = amplitude*np.exp(x@[a, b])/y-1.
    cost = np.mean(residual**2)
    if cost < 1.e-6 or len(y) < 8 or len(basis) < 2:
        return [piece]
    # Search every pair by two-column least squares, without a prescribed exponent grid.
    cols = np.exp(x@basis.T)/y[:, None]
    left, right = np.triu_indices(len(basis), 1)
    gram = cols.T@cols
    norms, rhs = gram.diagonal(), cols.sum(0)
    det = norms[left]*norms[right]-gram[left, right]**2
    keep = det > 1.e-5*norms[left]*norms[right]
    if not keep.any():
        return [piece]
    i, j, det = left[keep], right[keep], det[keep]
    p = (rhs[i]*norms[j]-rhs[j]*gram[i, j])/det
    q = (rhs[j]*norms[i]-rhs[i]*gram[i, j])/det
    errors = ((cols[:, i]*p+cols[:, j]*q-1.)**2).mean(0)
    winner = errors.argmin()
    if errors[winner] > .10*cost:
        return [piece]
    return [[float(w[winner]), *basis[t[winner]].tolist()] for w, t in ((p, i), (q, j))]


def fit(lengths, laws):
    """Fit every coefficient by the same procedure, with no target observations."""
    lengths = _lengths(lengths, (len(laws), 2))
    if len(laws) < 6:
        raise ValueError('Need at least six independent source fits')
    index = int(np.argmax(np.bincount([law.index+1 for law in laws])))-1
    same = np.array([law.index == index for law in laws])
    selected = [law for law in laws if law.index == index]
    factor = float(np.median([law.factor for law in selected]))
    center = np.exp(np.mean(np.log(lengths[same]), axis=0))
    relative = lengths[same]/center
    x = np.column_stack((np.ones(len(selected)), np.log(relative)))
    raw = np.column_stack((np.ones(len(selected)), relative-1.))
    if len(selected) < 5 or np.linalg.matrix_rank(x) < 3:
        raise ValueError('Need a common denominator and independent length variation')
    triples = np.array(list(combinations(range(len(x)), 3)))
    triples = triples[abs(np.linalg.det(x[triples])) > 1.e-9]
    if not len(triples):
        raise ValueError('Ill-conditioned source lengths')
    inv = np.linalg.inv(x[triples])
    weights = np.stack([law.weights for law in selected])
    singles = []
    for row, axis in np.argwhere(np.count_nonzero(weights, axis=0) > len(x)//2):
        result = _single(x, weights[:, row, axis], triples, inv)
        if result is not None:
            singles.append((int(row), int(axis), *result))
    # Transfer powers found in other channels. Both measurement permutations are eligible.
    powers = np.array([s[-1][1:] for s in singles]).reshape(-1, 2)
    basis = np.concatenate((powers, powers[:, ::-1]))
    terms = []
    for j, k, keep, piece in singles:
        y = weights[keep, j, k]
        pieces = _mixture(x[keep, 1:], y, piece, basis)
        affine = np.linalg.lstsq(raw[keep], y, rcond=None)[0]
        terms.append([j, k, pieces, affine.tolist()])
    return Scaling(center, index, factor, terms)
