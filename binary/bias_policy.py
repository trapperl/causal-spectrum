"""Estimate when to trust a stored binary prediction using only noisy reports."""
from itertools import combinations

import numpy as np

from logic_rules import binary_array, masks, partition

READ, KEEP, REVERSE = range(3)
CHARGE = 8
EXCEPTION_CHARGE = 12


def _evidence(prior, readings):
    p = binary_array(np.asarray(prior)[:, None])
    r = binary_array(readings)
    if r.shape != (len(p), 3):
        raise ValueError('Need three readings per prediction')
    a, b, c = masks(r ^ p)
    valid = masks(np.ones_like(p))[0]
    return valid, (a, b, c, (a ^ b) | (b ^ c))


def costs(cell, evidence):
    """Disagreement with withheld readings, ignoring bits outside this cell.

    A constant prediction faces each of the three reports. To estimate
    whether fresh evidence is useful, predict each from its neighbor in
    a cycle. Every non-unanimous triple has exactly two disagreements.
    """
    a, b, c, split = evidence
    keep = (cell & a).bit_count() + (cell & b).bit_count() + (cell & c).bit_count()
    return 2 * (cell & split).bit_count(), keep, 3 * cell.bit_count() - keep


def fit(x, prior, readings, width=3, charge=CHARGE, inverse=True):
    """Find a small set of context bits and an action for each pattern."""
    x = binary_array(x)
    if len(x) != len(prior) or not 0 <= width <= x.shape[1] or charge < 0:
        raise ValueError('Invalid dimensions, width or cost')
    valid, evidence = _evidence(prior, readings)
    columns = masks(x)
    best = None
    for size in range(width + 1):
        for keys in combinations(range(len(columns)), size):
            table = []
            score = charge * ((1 << size) - 1)
            for cell in partition(valid, columns, keys):
                losses = costs(cell, evidence)
                least = min(losses if inverse else losses[:2])
                table.append(losses.index(least))  # Ties and empty cells prefer READ.
                score += least
            if best is None or score < best['score']:
                best = dict(keys=list(keys), actions=table, score=score)
    return best


def decide(model, x):
    """Make the trust decision before seeing this row's readings."""
    code = np.zeros(len(x), dtype=np.intp)
    for col in model['keys']:
        code = 2*code + x[:, col]
    return np.asarray(model['actions'], dtype=np.int8)[code]


def predict(action, prior, readings):
    direct = readings.sum(axis=1) >= 2
    return np.where(action == READ, direct, prior ^ (action == REVERSE)).astype(np.int8)


def rolling(x, prior, readings, start, block=32, window=128):
    """Use the whole calibration prefix once, then reopen from recent evidence."""
    if not 0 < start < len(x) or block <= 0 or window <= 0:
        raise ValueError('Invalid boundary or update schedule')
    actions = []
    for t in range(start, len(x), block):
        train = slice(0 if t == start else max(0, t - window), t)
        model = fit(x[train], prior[train], readings[train])
        actions.append(decide(model, x[t:t+block]))
    return np.concatenate(actions)


def fit_exception(suffixes, prior, readings, charge=EXCEPTION_CHARGE):
    """Find at most one exception in a trie of observed action endings.

    The first column is the most recent action. A rule has to improve on
    keeping memory by more than the fixed cost of adding an exception.
    """
    s = np.asarray(suffixes)
    if (s.ndim != 2 or len(s) != len(prior) or not s.shape[1] or charge < 0
            or s.dtype.kind not in 'iu' or not np.isin(s, [0, 1, 2]).all()):
        raise ValueError('Expected a matrix of recent actions and a valid cost')
    valid, evidence = _evidence(prior, readings)
    columns = [masks((s == a).astype(np.uint8)) for a in range(3)]
    best = dict(ending=[], action=KEEP, gain=0)
    frontier = [((), valid)]
    for k in range(s.shape[1]):
        children = []
        for path, parent in frontier:
            for action in range(3):
                cell = parent & columns[action][k]
                # Each additional observation can contribute at most three.
                if 3*cell.bit_count() <= max(charge, best['gain']):
                    continue
                path2 = path + (action,)
                losses = costs(cell, evidence)
                gain = losses[KEEP] - min(losses)
                if gain > max(charge, best['gain']):
                    best = dict(ending=list(path2), action=losses.index(min(losses)), gain=gain)
                children.append((path2, cell))
        frontier = children
    return best


def exception_actions(model, suffixes):
    ending = model['ending']
    matches = (suffixes[:, :len(ending)] == ending).all(axis=1)
    return np.where(matches, model['action'], KEEP).astype(np.int8)
