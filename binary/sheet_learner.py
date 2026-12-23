"""Act on a spreadsheet using two-bit observations and anonymous buttons.

The learner gets only a goal's 16 examples and an edit callback. The callback
takes book indices, button positions and two values. No hidden formula,
button name, previous solution or audit score is available here.
"""
import numpy as np

from sheet_search import search, UNKNOWN

BATCH = 12
CELLS = 96


def empty(n):
    return np.full((n, 6, 4, 4), UNKNOWN, dtype=np.uint8)


def demand(table, rows, programs):
    """Count missing contexts when replaying the current plan on the examples."""
    n = len(table)
    i, j = np.arange(n)[:, None], np.arange(16)
    flat = table.reshape(n, CELLS)
    counts = np.zeros_like(flat, dtype=np.int16)
    leaves = []
    for inst in (0, 1):
        b, l, r = programs[:, inst].T
        key = 16*b[:, None] + 4*rows[i, j, l[:, None]] + rows[i, j, r[:, None]]
        value = flat[i, key]
        np.add.at(counts, (i, key), value == UNKNOWN)
        leaves.append(value.astype(np.int16))
    d, e = leaves
    key = 16*programs[:, 2, 0, None] + 4*d + e
    ready = (d != UNKNOWN) & (e != UNKNOWN)
    key[~ready] = 0
    np.add.at(counts, (i, key), ready & (flat[i, key] == UNKNOWN))
    return counts


def match(prior, ask, directed=True):
    """Reidentify buttons by behavior. Previously unknown cells are wildcards.

    The new layout contains the same operations in an unknown permutation.
    Never guess a correspondence or inspect the permutation. Each new button
    starts compatible with every old one. Prefer a context that separates
    the most remaining pairs. Stop if no separation is known. Reuse a value
    only if all compatible old buttons explicitly support that value.
    """
    n = len(prior)
    memory = prior.reshape(n, 6, 16)
    seen = empty(n).reshape(n, 6, 16)
    compatible = np.ones((n, 6, 6), dtype=bool)
    paid = np.zeros(n, np.int64)
    for _ in range(16):
        # For each pair that a test distinguishes there are two different
        # known outcomes. Unknown outcomes do not rule out any prediction.
        counts = np.stack([(compatible.astype(np.int16) @ (memory == v).astype(np.int16))
                           for v in range(4)], axis=-1)
        size = counts.sum(axis=-1)
        score = size*size - (counts*counts).sum(axis=-1)
        # Control uses the first untried cell while a separation is possible.
        active = (score.max(axis=-1) > 0)
        a, b = np.nonzero(active)
        if not len(a):
            break
        key = (score if directed else seen == UNKNOWN)[a, b].argmax(axis=1)
        if (seen[a, b, key] != UNKNOWN).any():
            raise AssertionError('Repeated alignment test')
        value = ask(a, b, key//4, key%4)
        seen[a, b, key] = value
        np.add.at(paid, a, 1)
        old = memory[a, :, key]
        compatible[a, b] &= (old == UNKNOWN) | (old == value[:, None])
    if not compatible.any(axis=-1).all():
        raise AssertionError('The button library changed beyond a permutation')
    # Incompatible entries are ignored in the bounds. Even one surviving
    # unknown prevents the transfer of a value to that input pair.
    selected = compatible[..., None]
    rows = memory[:, None, :, :]
    lo = np.where(selected, rows, UNKNOWN).min(axis=2)
    hi = np.where(selected, rows, 0).max(axis=2)
    copied = (lo == hi) & (hi < UNKNOWN) & (seen == UNKNOWN)
    seen[copied] = lo[copied]
    return seen.reshape(n, 6, 4, 4), paid


def solve(prior, rows, goal, order, ask, planner, directed=True):
    """Stop at the first fully explained set of demos, without audit feedback.

    Plan after every 12 new button observations. An incomplete last batch
    is charged only for its actual size. Previously learned values cost zero.
    """
    n = len(rows)
    table = prior.copy()
    memory = table.reshape(n, CELLS)
    paid = np.zeros(n, np.int64)
    passes = np.zeros_like(paid)
    result = np.zeros((n, 3, 3), dtype=np.int64)
    ties = np.zeros(n, np.int64)
    pending = np.arange(n)
    for _ in range(1 + CELLS//BATCH):
        passes[pending] += 1
        program, stats = planner(table[pending], rows[pending], goal[pending])
        done = (stats[:, :2] == 0).all(axis=1)
        result[pending[done]] = program[done]
        ties[pending[done]] = stats[done, 2]
        pending = pending[~done]
        if not len(pending):
            return dict(program=result, paid=paid, ties=ties, searches=passes), table
        top, keys = choose(table[pending], rows[pending], program[~done],
                           order[pending], directed)
        ix = np.arange(len(pending))[:, None]
        valid = keys[ix, top] >= 0
        if not valid.any(axis=1).all():
            raise AssertionError('No consistent plan with a complete table')
        book = np.broadcast_to(pending[:, None], top.shape)[valid]
        context = top[valid]
        memory[book, context] = ask(book, context//16, context//4 % 4, context % 4)
        paid[pending] += valid.sum(axis=1)
    raise AssertionError('Exceeded the finite context budget')


def choose(table, rows, program, order, directed):
    keys = order.astype(np.int32)
    if directed:
        keys += CELLS*demand(table, rows, program)
    keys[table.reshape(len(table), CELLS) != UNKNOWN] = -1
    return np.argsort(-keys, axis=1, kind='stable')[:, :BATCH], keys


def practice(prior, rows, goal, order, ask, planner, directed):
    """Spend just 12 edits on this goal, even if a solution is already known.

    This stream has its own memory. Diagnostic rollouts that continue to
    explore until a demo fit never feed any answers back into this stream.
    """
    program = planner(prior, rows, goal)[0] if directed else None
    keys, score = choose(prior, rows, program, order, directed)
    book = np.arange(len(prior))[:, None]
    if (score[book, keys] < 0).any():
        raise AssertionError('Insufficient fresh tests')
    updated = prior.copy()
    updated.reshape(len(prior), CELLS)[book, keys] = ask(
        np.repeat(book[:, 0], BATCH), (keys//16).ravel(),
        (keys//4 % 4).ravel(), (keys % 4).ravel()).reshape(keys.shape)
    return updated
