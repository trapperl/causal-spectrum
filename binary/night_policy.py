"""Learn when to stop and whether to reopen memory from noisy future feedback."""
import numpy as np

from night_features import KEEP, REVERSE, PATCH, LIBRARY
from night_search import BLOCK, STAGES
from night_world import AUDIT, FEEDBACK

DEFER, WAIT, OPEN = 4, 5, 6
ACTIONS = ('keep', 'reverse', 'patch', 'library', 'defer')
BINS, REFINEMENTS = 17, 5*5*4*2
UNIT, READ_COST, SEARCH_COST, DEFER_COST = 1024, 1, 16, 352
PRICE = BLOCK * READ_COST
SUPPORTS = (8, 64, 256)


def _choose(states, costs, support, refined=False):
    """Select an action by empirical cost within each context partition.

    Sparse refined groups back off to the same prior disagreement class,
    then to the global decision. Ties use the lowest numbered action.
    """
    width = REFINEMENTS if refined else 1
    size = BINS * width
    count = np.bincount(states, minlength=size)
    keys = sorted(costs)
    totals = np.column_stack([np.bincount(states, weights=costs[k], minlength=size)
                              for k in keys]).astype(np.int64)
    parent = totals.reshape(BINS, width, -1).sum(1)
    parent_count = count.reshape(BINS, width).sum(1)
    parent[parent_count < support] = totals.sum(0)
    if refined:
        thin = count < support
        totals[thin] = np.repeat(parent, width, axis=0)[thin]
    else:
        totals = parent
    choices = np.asarray(keys, dtype=np.int8)[totals.argmin(1)]
    # Use the realized cost of this group's action to train the previous
    # decision. Taking a minimum within each episode would leak hindsight.
    realized = np.empty(len(states), dtype=np.int32)
    chosen = choices[states]
    for key, cost in costs.items():
        selected = chosen == key
        realized[selected] = cost[selected]
    return choices, realized


def fit(passive, active, errors, support, mode='adaptive'):
    """Backward induction from training panels of noisy future responses."""
    if mode not in ('adaptive', 'fixed', 'memory') or support <= 0:
        raise ValueError('Invalid policy setting')
    n = len(passive)
    if passive.shape != (n, STAGES) or active.shape != passive.shape or not n:
        raise ValueError('Invalid state arrays')
    if errors.shape != (n, STAGES, 4) or errors.min() < 0 or errors.max() > FEEDBACK:
        raise ValueError('Expected training feedback')
    pre = np.empty((STAGES, BINS), dtype=np.int8)
    post = np.full((STAGES, BINS*REFINEMENTS), DEFER, dtype=np.int8)
    defer = np.full(n, DEFER_COST, np.int32)
    for t in reversed(range(STAGES)):
        future = t+1 < STAGES and mode != 'fixed'
        terminal = errors[:, t, :].astype(np.int32) * (UNIT//FEEDBACK)
        costs = {KEEP: terminal[:, KEEP], REVERSE: terminal[:, REVERSE], DEFER: defer}
        if mode != 'memory':
            after = {i: terminal[:, i] for i in range(4)}
            after[DEFER] = defer
            if future:
                after[WAIT] = next_active + PRICE + SEARCH_COST
            post[t], next_active = _choose(active[:, t], after, support, refined=True)
            costs[OPEN] = next_active + SEARCH_COST
        if future:
            costs[WAIT] = next_passive + PRICE
        pre[t], next_passive = _choose(passive[:, t], costs, support)
    return dict(pre=pre, post=post, support=support, mode=mode)


def decide(policy, passive, active, start=0):
    """Roll the policy forward. Look at search features only after OPEN."""
    if not 0 <= start < STAGES:
        raise ValueError('Invalid starting stage')
    n = len(passive)
    pending = np.arange(n)
    opened = np.zeros(n, dtype=bool)
    searches = np.zeros(n, dtype=np.int32)
    stop = np.full(n, -1, dtype=np.int32)
    action = np.full(n, WAIT, dtype=np.int8)
    for t in range(start, STAGES):
        before = pending[~opened[pending]]
        action[before] = policy['pre'][t, passive[before, t]]
        opened[before] = action[before] == OPEN
        after = pending[opened[pending]]
        searches[after] += 1
        action[after] = policy['post'][t, active[after, t]]
        done = action[pending] != WAIT
        stop[pending[done]] = t
        pending = pending[~done]
        if not len(pending):
            break
    if len(pending) or (action > DEFER).any():
        raise ValueError('Policy failed to terminate')
    return dict(action=action, probes=(stop+1)*BLOCK, searches=searches)


def cost(decision, errors, width):
    """Compute actual loss with a fixed charge for abstention and effort."""
    action, probes, searches = (decision[k] for k in ('action', 'probes', 'searches'))
    t = np.maximum(0, probes//BLOCK - 1)
    misses = errors[np.arange(len(t)), t, np.minimum(action, LIBRARY)].astype(np.int32)
    misses[action == DEFER] = 0
    risk = np.where(action == DEFER, DEFER_COST, misses * (UNIT//width))
    return misses, risk + READ_COST*probes + SEARCH_COST*searches


def learn(train, dev):
    """Select pooling support and the best fixed budget on separate examples."""
    def tune(mode):
        trials = []
        for support in SUPPORTS:
            model = fit(train['passive'], train['active'], train['errors'], support, mode)
            for t in range(STAGES if mode == 'fixed' else 1):
                d = decide(model, dev['passive'], dev['active'], t)
                total = cost(d, dev['errors'], FEEDBACK)[1].sum()
                trials.append((int(total), t, support, model))
        objective, start, _, best = min(trials, key=lambda row: row[:3])
        return dict(best, start=start, dev_cost=objective)
    return {key: tune(key) for key in ('adaptive', 'fixed', 'memory')}


def policies(models, passive, active):
    """Paired controls for validation budget, memory and search."""
    n = len(passive)
    def constant(action, probes, searches):
        return dict(action=np.full(n, action, np.int8), probes=np.full(n, probes, np.int32),
                    searches=np.full(n, searches, np.int32))
    results = dict(trust=constant(KEEP, 0, 0), full_search=constant(LIBRARY, 96, 1))
    for key, m in models.items():
        results[key] = decide(m, passive, active, m['start'])
    for budget in (24, 48, 96):
        results['fixed_'+str(budget)] = decide(models['fixed'], passive, active,
                                               budget//BLOCK-1)
    return results


def metrics(decision, errors, mask):
    """Integer sufficient statistics. Report coverage alongside answered accuracy."""
    misses, loss = cost(decision, errors, AUDIT)
    a, p, s = (decision[k][mask] for k in ('action', 'probes', 'searches'))
    answered = a != DEFER
    prior = errors[mask, 0, KEEP]
    diff = prior.astype(np.int32) - misses[mask]
    values = dict(n=len(a), answered=int(answered.sum()), errors=int(misses[mask].sum()),
                  loss=int(loss[mask].sum()), probes=int(p.sum()), searches=int(s.sum()),
                  opened=int((s > 0).sum()), perfect=int(((misses[mask] == 0) & answered).sum()),
                  improved=int(((diff > 0) & answered).sum()),
                  worsened=int(((diff < 0) & answered).sum()),
                  defer_prior_errors=int(prior[~answered].sum()))
    values.update({key: int((a == j).sum()) for j, key in enumerate(ACTIONS)})
    values.update({f'stop_{t}': int((p == t).sum()) for t in range(0, 97, BLOCK)})
    return values
