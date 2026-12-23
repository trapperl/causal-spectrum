"""009. Frozen two-press transfer audit, independent of the training loop."""
from itertools import combinations

import numpy as np


PAIRS = np.array(list(combinations(range(4), 2)))
FULL = 15


def issue(truth, seed):
    """Pick a feasible challenge per machine without exposing the witness.

    Hold the switches fixed. The target is a nonzero change to the four lamps
    which cannot be obtained by a single press at that setting. Randomize
    the order of all 96 (switches, distinct pair) witnesses. Targets can
    have different numbers of witnesses, so this is not uniform over targets.
    """
    n = len(truth)
    y = truth.reshape(n, 4, 16).transpose(0, 2, 1)
    values = y[:, :, PAIRS[:, 0]] ^ y[:, :, PAIRS[:, 1]]
    possible = (values != 0) & (values[..., None] != y[:, :, None, :]).all(axis=3)
    rng = np.random.default_rng([90009, seed])
    order = rng.permuted(np.broadcast_to(np.arange(96), (n, 96)), axis=1)
    pick = np.where(possible.reshape(n, 96), order, -1).argmax(axis=1)
    target = values.reshape(n, 96)[np.arange(n), pick]
    return pick//6, target, possible.any(axis=(1, 2))


def plan(known, pred, switches, target):
    """Use only learned effects. Return the first certified pair, or -1."""
    idx = np.arange(len(pred))[:, None]
    actions = switches[:, None]+16*np.arange(4)
    certain = known[idx, actions] == FULL
    votes = pred[idx, actions]
    a, b = PAIRS.T
    ok = certain[:, a] & certain[:, b] & ((votes[:, a] ^ votes[:, b]) == target[:, None])
    return np.where(ok.any(axis=1), ok.argmax(axis=1), -1)


def score_goals(truth, known, pred, seed):
    """Score the composed change from all lamps off. No feedback is returned."""
    truth, known, pred = map(np.asarray, (truth, known, pred))
    if truth.ndim != 2 or truth.shape[1] != 64 or any(
            a.shape != truth.shape or a.dtype.kind not in 'iu' or
            (a < 0).any() or (a > FULL).any() for a in (truth, known, pred)):
        raise ValueError('Expected equally sized (n, 64) four-bit masks')
    switches, target, feasible = issue(truth, seed)
    choice = plan(known, pred, switches, target)
    answered = feasible & (choice >= 0)
    a, b = PAIRS[np.maximum(choice, 0)].T
    idx = np.arange(len(choice))
    achieved = truth[idx, 16*a+switches] ^ truth[idx, 16*b+switches]
    return dict(goal_n=int(feasible.sum()), goal_answered=int(answered.sum()),
                goal_correct=int((answered & (achieved == target)).sum()),
                goal_wrong=int((answered & (achieved != target)).sum()),
                goal_defer=int((feasible & ~answered).sum()))
