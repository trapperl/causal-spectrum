"""128. Optimize a single 36-grain question with guaranteed readings.

A command acts on disjoint cyclic lines. By the marked forest theorem of
127, a line identifies all its directions exactly when its landing graph
is a forest with at most one occupied vertex per component. All lines must
pass and that suffices. Each grain needs one initially empty vertex in
its tree, so no line can have more than N//2 grains.
"""
from functools import lru_cache

import numpy as np

from theorem127 import criterion
from world126 import GRAINS, N


@lru_cache(maxsize=1)
def _catalogue():
    """Group every admissible line by count, in increasing integer order."""
    rows = [[] for _ in range(N//2+1)]
    for code in range(1 << N):
        sites = [i for i in range(N) if code >> i & 1]
        if criterion(N, (-1, 1), sites):
            rows[len(sites)].append(code)
    return tuple(np.array(group) for group in rows)


def _expand(codes):
    return ((codes[..., None] >> np.arange(N)) & 1).astype('u1')


def _optimize(weights):
    # Treat columns as rows for command 1. The index is 2*world+command.
    lines = np.stack([weights[..., 0], weights[..., 1].swapaxes(1, 2)], axis=1)
    lines = lines.reshape(-1, N, N)
    cap = N//2
    best = np.empty((*lines.shape[:2], cap+1))
    masks = np.empty(best.shape, dtype=int)
    for k, group in enumerate(_catalogue()):
        scores = lines.reshape(-1, N) @ _expand(group).astype(float).T
        index = scores.argmax(1)
        best[..., k] = scores[np.arange(len(index)), index].reshape(-1, N)
        masks[..., k] = group[index].reshape(-1, N)

    # For budget g on the first t lines, maximize the sum of the best
    # t-1 line score at g-k and the best k-grain score on line t.
    # Negative budgets and unreachable totals have score -infinity.
    dp = np.full((len(lines), cap+GRAINS+1), -np.inf)
    dp[:, cap] = 0
    previous = np.lib.stride_tricks.sliding_window_view(dp, cap+1, axis=1)[..., ::-1]
    counts = []
    for j in range(N):
        scores = previous + best[:, j, None, :]
        k = scores.argmax(2)
        counts.append(k)
        dp[:, cap:] = np.take_along_axis(scores, k[..., None], axis=2)[..., 0]

    command = dp[:, -1].reshape(-1, 2).argmax(1)
    chosen = 2*np.arange(len(weights))+command
    remaining = np.full(len(weights), GRAINS)
    codes = np.empty((len(weights), N), dtype=int)
    for j in reversed(range(N)):
        k = counts[j][chosen, remaining]
        codes[:, j] = masks[chosen, j, k]
        remaining -= k
    rows = _expand(codes)
    boards = np.where(command[:, None, None], rows.swapaxes(1, 2), rows)
    return command, boards, dp[chosen, -1]


def design(weights):
    """Maximize additive weights [batch, y, x, command] over readable boards.

    Return commands, uint8 boards and sums. Exact ties favor the smaller
    line code (site 0 is the low bit), then fewer grains on the latest
    line that differs in count, then command 0 at the final comparison.
    """
    w = np.asarray(weights)
    if (w.ndim != 4 or w.shape[1:] != (N, N, 2) or not len(w)
            or w.dtype.kind not in 'biuf'):
        raise ValueError('Expected a nonempty batch of two weights per site')
    w = w.astype(float, copy=False)
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('Expected finite nonnegative weights')
    with np.errstate(over='raise'):
        chunks = [_optimize(w[i:i+64]) for i in range(0, len(w), 64)]
    return tuple(np.concatenate(parts) for parts in zip(*chunks, strict=True))
