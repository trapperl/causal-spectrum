"""Nearest ink overlap for experiment 147, with exact integer scoring."""

from itertools import product

import numpy as np

from binary.judge146 import _pack


SCALE = 1_000_000
QUERY_BATCH = 32
BANK_BATCH = 1024


def _intersection(a, b):
    return np.bitwise_count(a[:, None, :] & b).sum(axis=2, dtype=np.int32)


def _scores(both, total):
    # At most 784 common dots, so the scaled numerator fits a signed int32.
    # A blank pair has zero common dots and receives a score of zero.
    return (SCALE * both // np.maximum(total - both, 1)).max(axis=1)


def nearest(queries, bank):
    """Return (fixed, shifted) Jaccard maxima floored to integer millionths.

    Both inputs are binary (n, 28, 28) stacks. The bank must be nonempty.
    Fixed uses the identity. Shifted permits offsets -1, 0, 1 in each axis,
    including the identity. Ink translated outside the frame stays in the
    union. Blank queries always score zero.
    """
    queries = np.asarray(queries)
    qbits, qink = _pack(queries)
    bbits, bink = _pack(bank)
    if not len(bbits):
        raise ValueError("Need a nonempty comparison bank")
    fixed = np.zeros(len(queries), dtype=np.int32)
    shifted = np.zeros_like(fixed)
    for start in range(0, len(queries), QUERY_BATCH):
        rows = slice(start, start + QUERY_BATCH)
        padded = np.pad(queries[rows], ((0, 0), (1, 1), (1, 1)))
        views = [_pack(padded[:, y:y+28, x:x+28])[0]
                 for y, x in product(range(3), repeat=2) if (y, x) != (1, 1)]
        for j in range(0, len(bbits), BANK_BATCH):
            refs = slice(j, j + BANK_BATCH)
            total = qink[rows, None] + bink[refs]
            best = _intersection(qbits[rows], bbits[refs])
            fixed[rows] = np.maximum(fixed[rows], _scores(best, total))
            # The two original ink counts stay fixed, so maximizing the
            # intersection also maximizes Jaccard for each pair of pictures.
            for view in views:
                np.maximum(best, _intersection(view, bbits[refs]), out=best)
            shifted[rows] = np.maximum(shifted[rows], _scores(best, total))
    return fixed, shifted
