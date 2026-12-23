"""Learn when a new source merits another reading after a primary decision."""
import numpy as np

from night_policy import DEFER as PRIMARY_DEFER, DEFER_COST, UNIT
from opinion_inputs import CHECKS

BASE, OLD, INVERT, ABSTAIN, ASK = range(5)
MIN_ROWS = 32
PRICES = (4, 16, 64)
DEFAULT_PRICE = 16


def encode(action, disagreement, prior, reports):
    """At step k use only the k paid readings and the frozen primary state."""
    if reports.shape != (len(action), CHECKS) or prior.shape != reports.shape:
        raise ValueError('Expected seven candidate rereadings')
    # Five bins of primary disagreement, then five possible primary actions.
    context = (disagreement.astype(np.int32) + 2)//4 + 5*action.astype(np.int32)
    count = np.zeros((len(action), CHECKS+1), dtype=np.int32)
    count[:, 1:] = (prior ^ reports).cumsum(1)
    return context[:, None]*(CHECKS+1) + count


def penalties(primary, errors, width):
    """Penalty for staying with the primary answer, memory, inverse or deferral."""
    if width not in (32, 64):
        raise ValueError('Expected 32 feedback or 64 audit bits')
    primary_err = errors[:, 0].astype(np.int32)
    factor = UNIT//width
    base = np.where(primary == PRIMARY_DEFER, DEFER_COST, primary_err*factor)
    old = errors[:, 1].astype(np.int32)*factor
    return np.column_stack((base, old, UNIT-old, np.full_like(old, DEFER_COST)))


def _choices(ids, costs):
    """Pool sparse bins by action and vote count, then by action alone."""
    counts = np.bincount(ids, minlength=200).reshape(5, 5, 8)
    sums = np.stack([np.bincount(ids, weights=v, minlength=200) for v in costs.T],
                    axis=1).astype(np.int64).reshape(5, 5, 8, -1)
    parent = sums.sum(1)
    # With too few examples at this vote count, fall back to primary action
    # alone. Unobserved actions conservatively preserve the primary decision.
    coarse = parent.sum(1)
    sparse = counts.sum(1) < MIN_ROWS
    parent[sparse] = np.broadcast_to(coarse[:, None, :], parent.shape)[sparse]
    thin = counts < MIN_ROWS
    sums[thin] = np.broadcast_to(parent[:, None, :, :], sums.shape)[thin]
    return sums.reshape(200, -1).argmin(1).astype(np.int8)


def fit(states, costs, price):
    """Train by backward induction on disagreement with separate noisy feedback."""
    if price < 0 or states.shape != (len(costs), CHECKS+1) or costs.shape[1:] != (4,):
        raise ValueError('Invalid panel or price')
    fixed = np.empty((CHECKS+1, 200), dtype=np.int8)
    adaptive = np.empty_like(fixed)
    rows = np.arange(len(costs))
    for t in reversed(range(CHECKS+1)):
        ids = states[:, t]
        fixed[t] = _choices(ids, costs)
        possible = costs if t == CHECKS else np.column_stack((costs, future+price))
        adaptive[t] = fixed[t] if t == CHECKS else _choices(ids, possible)
        future = possible[rows, adaptive[t, ids]]
    return dict(adaptive=adaptive, fixed=fixed)


def select_fixed(table, states, costs, price):
    rows = np.arange(len(costs))
    scores = [int(costs[rows, table[t, states[:, t]]].sum()) + price*t*len(rows)
              for t in range(CHECKS+1)]
    return int(np.argmin(scores))


def decide(table, states, fixed=None):
    """Return the terminal decision and the number of readings consumed."""
    if fixed is not None:
        if not 0 <= fixed <= CHECKS:
            raise ValueError('Invalid fixed budget')
        return table[fixed, states[:, fixed]], np.full(len(states), fixed, np.int8)
    action = np.full(len(states), ASK, np.int8)
    taken = np.zeros(len(states), np.int8)
    for t in range(CHECKS+1):
        live = np.flatnonzero(action == ASK)
        if not len(live):
            break
        action[live] = table[t, states[live, t]]
        taken[live] = t
    if np.any(action == ASK):
        raise ValueError('Unterminated decision')
    return action, taken
