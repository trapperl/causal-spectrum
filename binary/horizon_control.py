"""068–069. Cross two history lengths and resolutions, then test longer rollouts."""
from hashlib import sha256
from itertools import product

import numpy as np

from direct_control import N, history
from glide_experiment import _count
from glide_scene import stream
from rollout_control import encode, fixed_path, measure, plans as short_plans
import rollout_memory
import rule_memory


LENGTH = {'068': 8, '069': 32}
CHECKS = {'068': (1, 2, 4, 8), '069': (8, 16, 24, 32)}
COMMON = ('compact', 'rules', 'current', 'fine', 'fixed_gap', 'no_action', 'hold')
METHODS = {'068': COMMON+('packed',), '069': COMMON+('refreshed',)}
GROUPS = {s: dict.fromkeys(tuple(f'step{i}' for i in CHECKS[s])+('path', 'effect'),
                           METHODS[s]) for s in LENGTH}
# The left branch starts with 0. Choose uniformly among six subsequent holds
# that give at least two changes across the seven holds. Opposite for the right.
CONTINUATIONS = np.array([v for v in product((0, 1), repeat=6)
                          if sum(a != b for a, b in zip((0,)+v[:-1], v)) >= 2], np.uint8)


def comparisons(study):
    # The rules have no candidate searches. The 068 packed control shares its prefix.
    return LENGTH[study]*N + (11*N//2 if study == '068' else 0)


def plans(study, base, n):
    starts = short_plans(base, n)
    if study == '068':
        return starts
    if study != '069':
        raise ValueError('Unknown study')
    indices = stream(base, 69004).integers(len(CONTINUATIONS), size=n//2)
    suffix = np.repeat(CONTINUATIONS[indices], 2, axis=0)
    suffix[1::2] ^= 1
    return np.concatenate((starts, suffix.repeat(4, axis=1)), axis=1)


def forecast(study, x, delta, query, actions, rank, guard):
    """No test labels, hidden parameters or simulator state enter this function."""
    compact = rule_memory.fit(x, delta, current=True, bins=32)
    states = compact.rollout(query, actions)
    digest = sha256(states.astype('<i8', copy=False).tobytes()).hexdigest()
    guesses = dict(compact=states[:, :, :2],
                   no_action=compact.rollout(query, actions, ignore_action=True)[:, :, :2],
                   hold=np.broadcast_to(query[:, None, -4:-2], states[:, :, :2].shape))
    for name, opts in (('rules', {}), ('current', dict(current=True)), ('fine', dict(bins=32))):
        guard()
        model = rule_memory.fit(x, delta, **opts)
        guesses[name] = model.rollout(query, actions)[:, :, :2]
    guard()
    bank = rollout_memory.fit(x, delta)
    guesses['fixed_gap'] = fixed_path(bank, delta, query, actions, rank)[:, :, :2]
    if study == '068':
        guard()
        guesses['packed'] = bank.forked(query, actions, rank)[:, :, :2]
    return compact, guesses, digest


def refreshed(compact, query, actions, actual):
    """Only this diagnostic appends the measured sample after predicting each step."""
    history = query.astype(np.int64)
    predictions = []
    for t, push in enumerate(actions.T):
        predictions.append(compact.step(history, push)[:, :2])
        if t+1 < actions.shape[1]:
            history = np.concatenate((history[:, 4:], actual[:, t]), axis=1)
    return np.stack(predictions, axis=1)


def score(study, guess, truth):
    steps = LENGTH[study]
    if guess.shape != truth.shape or guess.shape[1:] != (steps, 2) or len(guess) % 2:
        raise ValueError('Expected a pair of complete paths for each body')
    err = (guess.astype(np.int64)-truth.astype(np.int64)).reshape(-1, 2, steps, 2)
    good = (np.abs(err) <= 100).all((1, 3))
    counts = {f'step{i}': _count(good[:, i-1]) for i in CHECKS[study]}
    counts['path'] = _count(good.all(1))
    counts['effect'] = _count((np.abs(err[:, 1, -1]-err[:, 0, -1]) <= 100).all(1))
    return counts


def run(study, base, n, rank, guard, trace=None):
    if study not in LENGTH or n < 16 or n % 16:
        raise ValueError('Invalid horizon block')
    guard()
    part = int(study)*1000
    x, train = history(base, N, part+1)
    pushes = np.repeat([0, 1], N//2)[:, None]
    delta = measure(base, train, pushes, part+2)[:, 0]-x[:, -4:]
    guard()
    initial, test = history(base, n//2, part+3)
    query = initial.repeat(2, axis=0)
    actions = plans(study, base, n)
    model, guesses, digest = forecast(study, x, delta, query, actions, rank, guard)
    saved = {name: encode(v) for name, v in guesses.items() if name != 'hold'}
    start = encode(initial)  # The hold baseline comes straight from this record.
    guard()
    actual = measure(base, test, actions, part+5, paired=True)
    if study == '069':
        guesses['refreshed'] = refreshed(model, query, actions, actual)
        saved['refreshed'] = encode(guesses['refreshed'])
    truth = actual[:, :, :2]
    totals = {g: {} for g in GROUPS[study]}
    for method, guess in guesses.items():
        for group, count in score(study, guess, truth).items():
            totals[group][method] = count
    result = dict(study=study, base=base, program=model.export(), initial=start,
                  actions=np.packbits(actions, axis=1, bitorder='little').tobytes().hex(),
                  observed=encode(truth), predictions=saved, state_digest=digest)
    if trace is not None:
        trace.update({k: v for k, v in result.items() if k != 'program'})
    return totals, result
