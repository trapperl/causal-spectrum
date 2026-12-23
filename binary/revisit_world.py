"""Matched streams of conflicting predictions with an unannounced source change."""
from functools import lru_cache
import json

import numpy as np

from reuse_scale import BANK


CONDITIONS = ('stable', 'swap', 'shared_feedback', 'all_shared', 'silent')


def _rng(seed, part):
    return np.random.default_rng([89011, seed, part])


@lru_cache(maxsize=1)
def _prior(seed, worlds, steps):
    """Run all recurring memories as one disjoint automaton, starting afresh per event."""
    rules = [e['rule'] for e in json.loads(BANK.read_text())['entries'] if len(e['worlds']) >= 2]
    starts = np.cumsum([0] + [len(r['out']) for r in rules[:-1]])
    edges = np.vstack([start + np.asarray(r['next']) for start, r in zip(starts, rules)])
    outputs = np.concatenate([r['out'] for r in rules]).astype(np.int8)
    shape = (worlds, steps)
    state = _rng(seed, 0).choice(starts, size=shape)
    lengths = _rng(seed, 1).integers(8, 29, size=shape, dtype=np.int8)
    symbols = _rng(seed, 2)
    for i in range(28):
        action = symbols.integers(3, size=shape, dtype=np.int8)
        state = np.where(i < lengths, edges[state, action], state)
    return outputs[state]


def make(seed, worlds=128, steps=1024, condition='swap'):
    """One candidate reading per source and event, with separate delayed feedback.

    Role 0 reads reality, 1 inherits the primary signal, and 2 guesses.
    The evaluator keeps roles, best, truth and switch hidden. The learner
    may request one report, with feedback released later by the caller.
    """
    if condition not in CONDITIONS or worlds <= 0 or steps < 3:
        raise ValueError('Expected a known condition, positive world count and at least three steps')
    shape = (worlds, steps)
    prior = _prior(seed, worlds, steps).copy()
    primary = 1 - prior
    truth = prior ^ _rng(seed, 3).integers(2, size=shape, dtype=np.int8)
    switch = _rng(seed, 4).integers(steps//3, 2*steps//3, size=worlds)
    after = np.arange(steps)[None, :] >= switch[:, None]
    roles = np.broadcast_to(np.arange(3, dtype=np.int8), (worlds, 3))
    initial = _rng(seed, 5).permuted(roles, axis=1)
    roles = np.broadcast_to(initial[:, None, :], shape + (3,)).copy()
    if condition in ('swap', 'shared_feedback'):
        roles ^= (roles != 2) & after[:, :, None]
    if condition == 'silent':
        # Both a fair guess and an independent report agree with primary half the time.
        roles = np.where(after[:, :, None], 2 - roles, roles)
    if condition == 'all_shared':
        roles.fill(1)
    best = (roles == 0).argmax(2).astype(np.int8)
    if condition == 'all_shared':
        best.fill(-1)

    # Individual read errors stay with the device, even when its role changes.
    noise = _rng(seed, 6).integers(10, size=roles.shape, dtype=np.int8) == 0
    coins = _rng(seed, 7).integers(2, size=roles.shape, dtype=np.int8)
    signal = np.where(roles == 0, truth[:, :, None], primary[:, :, None])
    reports = np.where(roles == 2, coins, signal ^ noise)
    check = np.where(after, primary, truth) if condition == 'shared_feedback' else truth
    feedback = check ^ (_rng(seed, 8).integers(10, size=shape, dtype=np.int8) == 0)
    return dict(prior=prior, primary=primary, truth=truth, reports=reports, feedback=feedback,
                best=best, switch=switch, roles=roles)
