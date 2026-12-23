"""011. Track hidden lamps and control a machine for 16 presses.

All policies use frozen transitions. Each episode keeps its switches fixed.
Independent streams [11901, base, part] draw passive actions (0), visible
lamp pairs (1), reading noise (2), target sequences (3), planning visibility
(4) and blind actions (5). No training or model selection uses these draws.
"""
from operator import index

import numpy as np


HORIZON = 16
HORIZONS = (1, 4, 8, 16)
TRACKING = ('filtered', 'current', 'last_seen', 'wrong_world', 'truth')
PLANNING = ('dp', 'myopic', 'open_loop', 'blind', 'truth',
            'partial_dp', 'partial_myopic', 'last_seen')
STATES = np.arange(16)
PAIRS = np.array([3, 5, 6, 9, 10, 12])
MISMATCH = np.array([i.bit_count() for i in range(16)])
REWARD = 4 - MISMATCH
MASS = 4096


def _panel(a, shape, limit):
    a = np.asarray(a)
    if (a.shape != shape or a.dtype.kind not in 'iu' or
            (a < 0).any() or (a >= limit).any()):
        raise ValueError(f'Expected integer array {shape} with values below {limit}')
    return a.astype(np.int64, copy=False)


def _observe(prior, visible, reading, noisy):
    """Quantize to 4096 parts and add one part per state before each reading.

    This floor keeps an erroneous transition model from ruling out a state
    forever. For two independent 10% bit errors the likelihoods with zero,
    one or two disagreements are proportional to 81, 9 or 1.
    """
    scaled = MASS*prior // prior.sum(axis=1, keepdims=True) + 1
    diff = (STATES ^ reading[:, None]) & visible[:, None]
    if noisy:
        return scaled * np.array([81, 9, 1])[MISMATCH[diff]]
    return scaled * (diff == 0)


def _advance(model, weights, action):
    """Sum every incoming weight, including when several states merge."""
    rows = np.arange(len(model))
    destinations = model[rows, action]
    prior = np.zeros_like(weights)
    np.add.at(prior, (rows[:, None], destinations), weights)
    return prior


def filter_states(model, actions, visible, readings, noisy=False, guard=lambda: None):
    """Infer the final state from time-zero and post-press observations only.

    Model axes are episode, button, state. Tapes are time-major. The initial
    belief is uniform and a tied final estimate uses the lowest state ID.
    """
    prior = np.ones((len(model), 16), dtype=np.int64)
    for t in range(len(actions)+1):
        guard()
        weights = _observe(prior, visible[t], readings[t], noisy)
        if t < len(actions):
            prior = _advance(model, weights, actions[t])
    return weights.argmax(axis=1)


def _counts(truth, pred):
    mistakes = MISMATCH[truth ^ pred]
    exact = dict(correct=int(np.count_nonzero(mistakes == 0)), n=truth.size)
    bits = dict(correct=int(4*truth.size-mistakes.sum()), n=4*truth.size)
    return exact, bits


def _passive(truth, model, wrong, start, actions, visible, noise, guard):
    """Only the separate open-loop forecast receives the true start state."""
    actual, forecast = start, start
    rows = np.arange(len(start))
    clean = np.empty_like(visible)
    clean[0] = start & visible[0]
    result = dict(forecast={})
    for t, action in enumerate(actions, 1):
        guard()
        actual = truth[rows, action, actual]
        forecast = model[rows, action, forecast]
        clean[t] = actual & visible[t]
        if t in HORIZONS:
            result['forecast'][f'step{t}'] = _counts(actual, forecast)[0]

    for name, noisy in (('tracking', False), ('tracking_noisy', True)):
        readings = clean ^ (visible & noise) if noisy else clean
        last = np.zeros_like(start)
        for mask, observed in zip(visible, readings):
            last = (last & ~mask) | observed
        estimates = dict(current=readings[-1], last_seen=last)
        for arm, table in (('filtered', model), ('wrong_world', wrong), ('truth', truth)):
            estimates[arm] = filter_states(table, actions, visible, readings, noisy, guard)
        result[name], result[name+'_bits'] = {}, {}
        for arm in TRACKING:
            exact, bits = _counts(actual, estimates[arm])
            result[name][arm] = exact
            result[name+'_bits'][arm] = bits
    return result


def action_values(model, targets, guard=lambda: None):
    """Exact finite-horizon Q values for fully observed deterministic states.

    Each target specifies the desired lamps *after* the corresponding action.
    Values fit in int16 for all 16 presses. Ties always take the first button.
    """
    rows = np.arange(len(model))[:, None, None]
    values = np.empty((len(targets), *model.shape), dtype=np.int16)
    future = np.zeros((len(model), 16), dtype=np.int16)
    for t in range(len(targets)-1, -1, -1):
        guard()
        state_value = future + REWARD[targets[t, :, None] ^ STATES]
        values[t] = state_value[rows, model]
        future = values[t].max(axis=1)
    return values


def _weighted_action(values, weights):
    # QMDP uses a belief-weighted fully observed value. This approximation
    # does not optimize future information gathering under partial visibility.
    return (values * weights[:, None, :]).sum(axis=2).argmax(axis=1)


def planning(truth, model, start, targets, visible, blind, guard=lambda: None):
    """Execute each policy on its own trajectory, using matched exogenous tapes."""
    n = len(start)
    rows = np.arange(n)
    q = action_values(model, targets, guard)
    oracle = action_values(truth, targets, guard)
    actual = {arm: start for arm in PLANNING}
    scores = {arm: np.zeros(n, np.int64) for arm in PLANNING}
    exact = {arm: 0 for arm in PLANNING}
    priors = {arm: np.ones((n, 16), np.int64) for arm in ('partial_dp', 'partial_myopic')}
    last = np.zeros(n, np.int64)
    imagined = start
    for t, target in enumerate(targets):
        guard()
        immediate = REWARD[model ^ target[:, None, None]]
        mask = visible[t]
        last = (last & ~mask) | (actual['last_seen'] & mask)
        actions = dict(dp=q[t, rows, :, actual['dp']].argmax(axis=1),
                       myopic=immediate[rows, :, actual['myopic']].argmax(axis=1),
                       open_loop=q[t, rows, :, imagined].argmax(axis=1), blind=blind[t],
                       truth=oracle[t, rows, :, actual['truth']].argmax(axis=1),
                       last_seen=q[t, rows, :, last].argmax(axis=1))
        imagined = model[rows, actions['open_loop'], imagined]
        for arm, prior in priors.items():
            weights = _observe(prior, mask, actual[arm] & mask, False)
            actions[arm] = _weighted_action(q[t] if arm == 'partial_dp' else immediate, weights)
            priors[arm] = _advance(model, weights, actions[arm])
        for arm in PLANNING:
            actual[arm] = truth[rows, actions[arm], actual[arm]]
            reward = REWARD[actual[arm] ^ target]
            scores[arm] += reward
            exact[arm] += int(np.count_nonzero(reward == 4))

    if any((scores[arm] > scores['truth']).any() for arm in PLANNING):
        raise AssertionError('A policy exceeded the true full-information reward limit')
    steps = n*len(targets)
    return dict(planning={k: dict(correct=int(v.sum()), n=4*steps) for k, v in scores.items()},
                planning_exact={k: dict(correct=v, n=steps) for k, v in exact.items()})


def run(base, truth, tables, reserved, guard=lambda: None):
    """Use all 16 lamp states at each of four reserved settings per world."""
    guard()
    base, n = index(base), len(truth)
    if n < 1:
        raise ValueError('Empty panel')
    truth = _panel(truth, (n, 4, 256), 16)
    tables = _panel(tables, (n, 4, 256), 16)
    reserved = _panel(reserved, (n, 64), 256)
    settings = np.sort(reserved, axis=1).reshape(n, 4, 16)
    if ((np.diff(settings.reshape(n, 64), axis=1) == 0).any() or
            not (settings % 16 == STATES).all() or (np.diff(settings//16, axis=2) != 0).any()):
        raise ValueError('Need four complete, distinct switch settings')
    start = (reserved & 15).ravel()
    switches = (reserved >> 4).ravel()
    rows = np.repeat(np.arange(n), 64)
    def expand(a):
        return a.reshape(n, 4, 16, 16)[rows, :, switches, :]
    actual, model = expand(truth), expand(tables)
    # Cyclic reassignment preserves the learned tables' marginal distribution.
    # A one-world fixture has no donor, so use a complemented prediction there.
    wrong = expand(np.roll(tables, 1, axis=0) if n > 1 else tables ^ 15)

    def rng(part):
        return np.random.default_rng([11901, base, part])
    shape = HORIZON, len(start)
    frames = HORIZON+1, len(start)
    actions = rng(0).integers(4, size=shape)
    visible = rng(1).choice(PAIRS, size=frames)
    flips = rng(2).integers(10, size=frames+(4,)) == 0
    noise = (flips * (1 << np.arange(4))).sum(axis=2)
    result = _passive(actual, model, wrong, start, actions, visible, noise, guard)
    targets = rng(3).integers(16, size=shape)
    planned = planning(actual, model, start, targets, rng(4).choice(PAIRS, size=shape),
                       rng(5).integers(4, size=shape), guard)
    return dict(**result, **planned)
