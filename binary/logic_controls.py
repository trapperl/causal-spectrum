"""Four one-step Boolean controls. Fit each action separately on the same rows."""
from functools import lru_cache

import numpy as np


def _matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or not x.shape[1] or not ((x == 0) | (x == 1)).all():
        raise ValueError('Expected a matrix of bits')
    return x.astype(np.uint8, copy=False)


def _literals(x):
    # Ties favor positive columns, then complements, then zero and one.
    zero = np.zeros((len(x), 1), dtype=np.uint8)
    return np.hstack((x, x ^ 1, zero, zero ^ 1))


def _permutation(state, outputs):
    """Exact minimum total bit errors. Resolve ties by smallest index tuple."""
    errors = (state[:, :, None] != outputs[:, None, :]).sum(0).tolist()

    @lru_cache(None)
    def solve(used):
        j = used.bit_count()
        if j == len(errors):
            return 0, ()
        candidates = []
        for i, row in enumerate(errors):
            if not (used & (1 << i)):
                loss, suffix = solve(used | (1 << i))
                candidates.append((row[j] + loss, (i,) + suffix))
        return min(candidates)

    return solve(0)[1]


def fit_controls(x, y):
    """The first y.shape[1] input columns carry the state, followed by distractors."""
    x, y = _matrix(x).copy(), _matrix(y).copy()
    width = y.shape[1]
    if width > x.shape[1] or len(x) != len(y) or not len(x):
        raise ValueError('Need paired examples and a complete input state')
    permutation = _permutation(x[:, :width], y)
    costs = (_literals(x)[:, :, None] != y[:, None, :]).sum(0)
    literal = costs.argmin(0)

    def check(q):
        q = _matrix(q)
        if q.shape[1] != x.shape[1]:
            raise ValueError('Input width differs from training')
        return q

    def nearest(q):
        # Hamming distance over all input columns. First training row wins a tie.
        q = check(q)
        found = np.empty((len(q), width), dtype=np.uint8)
        for first in range(0, len(q), 128):
            rows = q[first:first+128]
            distances = (rows[:, None, :] != x[None, :, :]).sum(-1)
            found[first:first+len(rows)] = y[distances.argmin(1)]
        return found

    return {
        'copy': lambda q: check(q)[:, :width].copy(),
        'literal': lambda q: _literals(check(q))[:, literal],
        'nearest': nearest,
        'permutation': lambda q: check(q)[:, permutation],
    }
