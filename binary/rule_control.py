"""067. Same sensor history, command forks and outcomes as 066 on fresh bodies."""
from hashlib import sha256

import numpy as np

from direct_control import N, history
from glide_scene import stream
from rollout_control import STEPS, encode, fixed_path, measure, plans, score
import rollout_memory
import rule_memory


METHODS = ('rules', 'current', 'fine', 'packed', 'fixed_gap', 'no_action', 'shuffled', 'hold')
GROUPS = {'067': dict.fromkeys(('step1', 'step2', 'step4', 'step8', 'path', 'effect'), METHODS)}


def comparisons(study):
    if study != '067':
        raise ValueError('Unknown study')
    # Only the two example-search baselines scan candidates.
    return 11*N//2 + STEPS*N


def forecast(x, delta, query, actions, permutations, rank, guard):
    model = rule_memory.fit(x, delta)
    full = model.rollout(query, actions)
    guesses = dict(rules=full[:, :, :2])
    digest = sha256(full.astype('<i8', copy=False).tobytes()).hexdigest()
    guesses['no_action'] = model.rollout(query, actions, ignore_action=True)[:, :, :2]
    guesses['hold'] = np.broadcast_to(query[:, None, -4:-2], full[:, :, :2].shape)
    guard()
    shuffled = np.concatenate([v[p] for v, p in zip(np.split(delta, 2), permutations, strict=True)])
    for name, labels, opts in (('current', delta, dict(current=True)),
                               ('fine', delta, dict(bins=32)), ('shuffled', shuffled, {})):
        variant = rule_memory.fit(x, labels, **opts)
        guesses[name] = variant.rollout(query, actions)[:, :, :2]
        guard()
    bank = rollout_memory.fit(x, delta)
    guesses['packed'] = bank.forked(query, actions, rank)[:, :, :2]
    guard()
    guesses['fixed_gap'] = fixed_path(bank, delta, query, actions, rank)[:, :, :2]
    return model, guesses, digest


def run(study, base, n, rank, guard, trace=None):
    if study != '067' or n < 16 or n % 16:
        raise ValueError('Invalid rule block')
    guard()
    x, train = history(base, N, 67001)
    single = np.repeat([0, 1], N//2)[:, None]
    delta = measure(base, train, single, 67002)[:, 0]-x[:, -4:]
    guard()
    initial, test = history(base, n//2, 67003)
    actions = plans(base, n)
    rng = stream(base, 67006)
    permutations = [rng.permutation(N//2) for _ in range(2)]
    model, guesses, digest = forecast(x, delta, initial.repeat(2, axis=0),
                                     actions, permutations, rank, guard)
    # Freeze every prediction, including the stationary rule's initial angles.
    saved = {method: encode(v) for method, v in guesses.items() if method != 'hold'}
    start = encode(initial)
    guard()
    truth = measure(base, test, actions, 67005, paired=True)[:, :, :2]
    totals = {g: {} for g in GROUPS[study]}
    for method, guess in guesses.items():
        for group, count in score(guess, truth).items():
            totals[group][method] = count
    result = dict(study=study, base=base, program=model.export(), initial=start,
                  actions=np.packbits(actions, axis=1, bitorder='little').tobytes().hex(),
                  observed=encode(truth), predictions=saved, state_digest=digest)
    if trace is not None:
        trace.update({k: v for k, v in result.items() if k != 'program'})
    return totals, result
