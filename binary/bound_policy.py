"""Learn when to ask, revise or leave a spreadsheet unresolved.

Fit uses the outcome of checking each leading formula on past tasks.
Deployment sees only matched-row counts, margins and disagreement.
"""
import numpy as np

OLD, NEW, DEFER, ASK = range(4)
WRONG, UNRESOLVED, PRICE = 100, 30, 1
HORIZON = 8
SUPPORT = 8
# Which tier leads, number of conflicts, kind of ambiguity, confidence gap.
BASE, SUB = 3*3*3, 3


def features(stats, split):
    old, new = stats[:, :, 0], stats[:, :, 1]
    a, b = old[..., 1], new[..., 1]
    tier = np.where(a < b, OLD, np.where(b < a, NEW, 2))
    errors = np.minimum(a, b)
    # Gap to the best behaviorally different formula, in either tier.
    gap = np.minimum(np.abs(a-b), np.where(a <= b, old[..., 3], new[..., 3]))
    status = np.where(gap > 0, 0, np.where(split, 1, 2))
    parent = (tier*3 + np.minimum(errors, 2))*3 + status
    detail = np.minimum(np.maximum(gap-1, 0), 2)
    return (parent*SUB+detail).astype(np.int64)


def _learn(state, losses):
    """Pool low-support contexts, preserving the option of declining a guess."""
    width = BASE*SUB
    counts = np.bincount(state, minlength=width)
    totals = np.zeros((width, losses.shape[1]), dtype=np.int64)
    np.add.at(totals, state, losses)
    pooled = totals.reshape(BASE, SUB, -1).sum(axis=1)
    thin = counts < SUPPORT
    totals[thin] = np.repeat(pooled, SUB, axis=0)[thin]
    choices = totals.argmin(axis=1).astype(np.int8)
    # No observations at the parent level means no empirical basis for a call.
    choices[np.repeat(counts.reshape(BASE, SUB).sum(1) == 0, SUB)] = DEFER
    realized = losses[np.arange(len(state)), choices[state]]
    return choices, realized


def fit(states, wrong):
    """Fit variable and fixed-length policies to separate, fully audited practice.

    For ASK, charge what the *learned* downstream policy actually did on a
    training example. Never give an earlier decision a hindsight minimum.
    """
    n = len(states)
    if states.shape != (n, 9) or not n or wrong.shape != (n, 9, 2):
        raise ValueError('Unexpected training layout')
    adaptive = np.empty((9, BASE*SUB), dtype=np.int8)
    fixed = np.empty_like(adaptive)
    for step in range(HORIZON, -1, -1):
        loss = np.column_stack((wrong[:, step].astype(np.int32)*WRONG,
                                np.full(n, UNRESOLVED, np.int32)))
        fixed[step], _ = _learn(states[:, step], loss)
        if step < HORIZON:
            loss = np.column_stack((loss, future+PRICE))
        adaptive[step], future = _learn(states[:, step], loss)
    return adaptive, fixed


def decide(policy, states, budget=None):
    """Deploy one stage at a time. A fixed budget uses only its terminal decision."""
    if budget is not None:
        if not 0 <= budget <= HORIZON:
            raise ValueError('Invalid fixed budget')
        return policy[budget, states[:, budget]], np.full(len(states), budget, np.int64)
    action = np.full(len(states), ASK, np.int8)
    stop = np.full(len(states), -1, np.int64)
    for step in range(HORIZON+1):
        active = np.flatnonzero(action == ASK)
        if not len(active):
            break
        action[active] = policy[step, states[active, step]]
        stop[active] = step
    if (action == ASK).any():
        raise AssertionError('Nonterminal policy')
    return action, stop


def score(action, stop, wrong):
    miss = wrong[np.arange(len(stop)), stop, np.minimum(action, NEW)]
    return PRICE*stop + np.where(action == DEFER, UNRESOLVED, WRONG*miss)


def fixed_budget(policy, states, wrong):
    """Choose a common query count on distinct development workbooks."""
    costs = [score(*decide(policy, states, step), wrong).sum()
             for step in range(HORIZON+1)]
    return int(np.argmin(costs))


def first_unique(stats):
    """Stop at the first single exact behavior. Defer if a clean fit is impossible."""
    exact = np.where(stats[..., 1] == 0, stats[..., 2], 0)
    count = exact.sum(axis=2)
    finished = count <= 1
    finished[:, -1] = True
    t = finished.argmax(axis=1)
    i = np.arange(len(t))
    chosen = np.where(count[i, t] == 1, exact[i, t].argmax(axis=1), DEFER)
    return chosen, t
