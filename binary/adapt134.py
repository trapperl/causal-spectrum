"""134. Choose an observation from the public calibration evidence alone."""
import numpy as np

import forest130
import influence133
import table130
import world129 as world


MIN_PAIRS, PROXIES = 16, 32
POLICIES = ('uncertainty', 'combined', 'adaptive')


def witnesses(known, positive):
    """Count distinct sites with both directions measured, by their XOR."""
    if known.ndim != 4 or not len(known):
        raise ValueError('Expected a batch of observed maps')
    k, x = table130.fields(known, positive)
    ones = x[..., 2].sum((1, 2))
    return k[..., 2].sum((1, 2))-ones, ones


def gate(known, positive):
    """True selects uncertainty alone. Unanimity is evidence, not a certificate."""
    zeros, ones = witnesses(known, positive)
    return (zeros+ones >= MIN_PAIRS) & ((zeros == 0) | (ones == 0))


def _simulate(known, positive, policy):
    if policy == 'adaptive':
        return ~gate(known, positive)
    if policy not in POLICIES:
        raise ValueError('Unknown policy')
    return np.full(len(known), policy == 'combined', bool)


def _solve(known, positive, table, simulate, selected):
    q = table130.infer(known, positive, table)[0]
    weights = table130.utility(q)
    if simulate.any():
        start, commands = selected
        if start.shape[:2] != (int(simulate.sum()), PROXIES):
            raise ValueError('Expected 32 independent proxy paths per selected world')
        weights[simulate] *= influence133.signals(q[simulate] >= table130.Q//2, start, commands)[2]
    return forest130.design(~known, weights)[:2]


def question(known, positive, table, policy, rng):
    """Single-policy implementation. Draw and simulate paths only where needed."""
    simulate = _simulate(known, positive, policy)
    draws = world._forecasts(rng, (int(simulate.sum()), PROXIES)) if simulate.any() else None
    return _solve(known, positive, table, simulate, draws)


def plan(known, positive, table, policy, proxies):
    """Paired implementation. Select the same proxy draws as the combined control."""
    simulate = _simulate(known, positive, policy)
    selected = None
    if simulate.any():
        if proxies is None or any(len(x) != len(known) for x in proxies):
            raise ValueError('Missing paired draws')
        selected = tuple(x[simulate] for x in proxies)
    return _solve(known, positive, table, simulate, selected)
