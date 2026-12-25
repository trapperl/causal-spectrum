"""130. Exact one-question design on cyclic lines, with integer priorities.

At fixed line length 24 and six grains, every landing component is a path:
a full cycle of edges at spacing two would need twelve grains. Two adjacent
origins mark one endpoint each. A chain at spacing two between two such
marks violates the 127 criterion. Equivalently, between consecutive gaps
of one in cyclic origin order, at least one gap must be three or larger.
Three consecutive origins are already a violation at the middle origin.
"""
import numpy as np


N, GRAINS = 24, 6
# The low 24 bits encode a line, preferring lower coordinates. One adjacent
# pair costs one whole mask, but six such penalties cost less than one unit
# of the primary score. A valid packed value has magnitude below 2**57.
PAIR = 1 << N
UNIT = 8*PAIR
FIRST = np.int64(1) << np.arange(N-1, -1, -1, dtype=np.int64)
INVALID = -(1 << 61)


def _parity(w):
    """One parity only. Match 129's lower-coordinate and even-parity ties."""
    by_parity = w.reshape(-1, N//2, 2)
    take = np.argsort(-by_parity, axis=1, stable=True)[:, :GRAINS]
    best = np.take_along_axis(by_parity, take, axis=1)
    feasible = best[:, -1] >= 0
    values = np.where(feasible, best.sum(1), -1)
    parity = values.argmax(axis=1)
    coords = 2*take[np.arange(len(w)), :, parity]+parity[:, None]
    masks = FIRST[coords].sum(axis=1)
    return np.where(feasible.any(1), masks, 0)


def _cyclic(w, forest):
    """Max-plus dynamic program over closed walks with exactly six ones.

    State 0 is a safe blank. State 1 ends in an unmarked origin. A new
    adjacent pair enters state 2, a chain with a mark at its left end.
    One blank after 2 enters 3. A new origin from 3 extends the chain.
    A second blank resets it. A new origin from 2 would create a second
    mark in the chain, so that transition is forbidden. Removing states
    2 and 3 forbids all adjacent pairs. Match the initial and final states
    to enforce the same constraints across the seam.
    """
    states = 4 if forest else 2
    # Axis order is state at the seam, count, independent lines. Each
    # tuple entry corresponds to the current state. Score is packed with
    # its tie breakers, so the winning mask needs no traceback storage.
    def empty():
        return np.full((states, GRAINS+1, len(w)), INVALID, dtype=np.int64)
    dp = [empty() for _ in range(states)]
    for start in range(states):
        dp[start][start, 0] = 0
    for j, weight in enumerate(w.T):
        credit = weight*UNIT+FIRST[j]
        safe = np.maximum(dp[0], dp[1])
        fresh = empty()
        fresh[:, 1:] = np.where(weight >= 0, dp[0][:, :-1]+credit, INVALID)
        if forest:
            np.maximum(safe, dp[3], out=safe)
            marked = empty()
            incoming = np.maximum(dp[1][:, :-1]-PAIR, dp[3][:, :-1])
            marked[:, 1:] = np.where(weight >= 0, incoming+credit, INVALID)
            dp = [safe, fresh, marked, dp[2]]
        else:
            dp = [safe, fresh]
    best = np.maximum.reduce([d[i, GRAINS] for i, d in enumerate(dp)])
    # Impossible paths starting at INVALID remain below -2**60 even
    # after six maximum credits. Zero marks a line with no valid choice.
    return np.where(best < -(1 << 60), 0, best & (PAIR-1))


def _unpack(w, masks):
    rows = (masks[:, None] & FIRST) != 0
    scores = (rows*w).sum(axis=1)
    return rows, np.where(masks != 0, scores, -1)


def _lines(w, mode):
    """Every line is a separate maximization. Negative sites are excluded."""
    rows, scores = _unpack(w, _parity(w))
    if mode != 'parity':
        more, values = _unpack(w, _cyclic(w, mode == 'forest'))
        improve = values > scores
        rows[improve] = more[improve]
        scores[improve] = values[improve]
    return rows, scores


def design(eligible, weights, mode='forest'):
    """Choose a command and a fully readable six-grain placement per line.

    Inputs have shape [batch, y, x, command]. Return commands, Boolean
    boards and total integer scores. Per line, keep the 129 solution if
    tied, then prefer fewer adjacent pairs and lower coordinates. On a
    tie between axes choose command zero. Raise if both axes fail.
    """
    eligible, weights = np.asarray(eligible), np.asarray(weights)
    if (eligible.ndim != 4 or eligible.shape[1:] != (N, N, 2)
            or not len(eligible) or eligible.dtype != np.bool_
            or weights.shape != eligible.shape or weights.dtype.kind not in 'iu'
            or weights.min() < 0 or weights.max() > 100_000_000
            or mode not in ('parity', 'separated', 'forest')):
        raise ValueError('Expected a Boolean mask, nonnegative integer utilities and a placement mode')
    commands = np.empty(len(weights), np.int64)
    boards = np.empty(eligible.shape[:-1], bool)
    totals = np.empty(len(weights), np.int64)
    for start in range(0, len(weights), 32):
        idx = slice(start, start+32)
        w = np.where(eligible[idx], weights[idx].astype(np.int64), -1)
        lines = np.stack([w[..., 0], w[..., 1].swapaxes(-1, -2)], axis=1)
        rows, scores = _lines(lines.reshape(-1, N), mode)
        scores = scores.reshape(-1, 2, N)
        value = np.where((scores < 0).any(axis=2), -1, scores.sum(axis=2))
        totals[idx] = value.max(axis=1)
        if (totals[idx] < 0).any():
            raise ValueError('Neither command admits a complete board')
        commands[idx] = value.argmax(axis=1)
        chosen = rows.reshape(-1, 2, N, N)
        boards[idx] = np.where(commands[idx, None, None],
                               chosen[:, 1].swapaxes(-1, -2), chosen[:, 0])
    return commands, boards, totals
