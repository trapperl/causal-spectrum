"""Experiment 149. Count local and distant matches to causal ink patterns."""

from dataclasses import dataclass

import numpy as np

from binary import strokes146 as strokes


_Y, _X = np.indices((28, 28)).reshape(2, -1)
FULL = np.logical_and.reduce([
    (0 <= _Y+dy) & (_Y+dy < 28) & (0 <= _X+dx) & (_X+dx < 28)
    for dy, dx in strokes.NEAR
])
_CLOSE = (np.abs(_Y[:, None]-_Y) <= 6) & (np.abs(_X[:, None]-_X) <= 6)
# Fix left and above in the low two bits. Once fixed, total ink is
# equivalent to ink in the other eight positions. This gives 36 groups.
GROUP = np.array([4*(c >> 2).bit_count() + (c & 3) for c in range(strokes.CODES)])
_GROUP_COUNT = int(GROUP.max()) + 1


@dataclass(frozen=True)
class Remote:
    """All tables are indexed by flat probe position, then exact 10-bit code."""

    near: np.ndarray
    n: np.ndarray
    k: np.ndarray
    group_n: np.ndarray
    group_k: np.ndarray
    eligible: np.ndarray


def _row(codes):
    """Count every occurrence once, including the exact code in its own group."""
    exact = np.bincount(codes, minlength=strokes.CODES)
    grouped = np.bincount(GROUP[codes], minlength=_GROUP_COUNT)
    return exact, grouped[GROUP]


def build(train):
    """Compute natural translation eligibility from eight training sketches.

    Nearby support includes the padded border. Distant support requires a
    complete ten-neighbor footprint. Ink counts refer to the center dot.
    """
    train = np.asarray(train)
    if train.shape != (8, 28, 28):
        raise ValueError("Expected eight binary 28 by 28 sketches")
    codes = strokes.contexts(train).reshape(8, -1).T.astype(np.intp)
    ink = train.reshape(8, -1).T.astype(bool)
    # Later probability calculations can multiply these counts by 1,000,000.
    near, n, k, group_n, group_k = np.empty((5, 784, strokes.CODES), dtype=np.int64)
    for p, close in enumerate(_CLOSE):
        near[p] = np.bincount(codes[close].ravel(), minlength=strokes.CODES)
        distant = FULL & ~close
        remote = codes[distant]
        n[p], group_n[p] = _row(remote.ravel())
        k[p], group_k[p] = _row(remote[ink[distant]])
    eligible = FULL[:, None] & (near == 0) & (n > 0) & (group_n > n)
    eligible[:, [0, strokes.CODES-1]] = False
    return Remote(near, n, k, group_n, group_k, eligible)
