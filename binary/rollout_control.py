"""066. Simulate eight commands from four initial readings and no further observations."""
from base64 import b64encode
from hashlib import sha256

import numpy as np

from direct_control import ACTIONS, N, history
from free_control import SENSOR
from glide_experiment import _count
from glide_scene import stream
import pend_discover as plant
import rollout_memory as memory
from travel_control import floating, _middle


STEPS = 8
TICKS = 4
METHODS = ('packed', 'frozen', 'no_action', 'hold', 'inertia', 'floating', 'fixed_gap',
           'refreshed')
GROUPS = {'066': dict.fromkeys(('step1', 'step2', 'step4', 'step8', 'path', 'effect'), METHODS)}


def comparisons(study):
    if study != '066':
        raise ValueError('Unknown study')
    # Packed uses eleven searches per pair. The other searches count per trajectory.
    return 11*N//2 + (3*STEPS+1)*N


def plans(base, n):
    """Rows in each pair share a mixed prefix, then fork left and right."""
    if n < 2 or n % 2:
        raise ValueError('Expected trajectory pairs')
    prefix = stream(base, 66004).integers(1, 15, size=n//2, dtype=np.uint8)
    codes = np.repeat(prefix, 2)
    codes[1::2] |= 240
    return np.unpackbits(codes[:, None], axis=1, bitorder='little')


def measure(base, state, actions, part, *, paired=False):
    """Evaluator only. Read angles and rates every four ticks, sharing noise within pairs."""
    bodies, z = state
    rng = stream(base, part)
    rows = len(bodies)
    if paired:
        bodies, z = np.repeat(bodies, 2, axis=0), np.repeat(z, 2, axis=0)
    if actions.shape[0] != len(bodies):
        raise ValueError('Missing action plan')
    path = []
    for push in actions.T:
        u = np.asarray(ACTIONS)[push]
        for _ in range(TICKS):
            z = plant.step(bodies[:, 2:], bodies[:, :2], z, u)
        noise = rng.normal(size=(rows, 4))*SENSOR
        if paired:
            noise = np.repeat(noise, 2, axis=0)
        reading = np.rint((z+noise)*1000)
        if not np.isfinite(reading).all() or (np.abs(reading) > 2**31-1).any():
            raise ValueError('Invalid sensor reading')
        path.append(reading.astype(np.int64))
    return np.stack(path, axis=1)


def floating_path(x, delta, query, actions):
    """Same feedback and increments, with standardized Euclidean retrieval."""
    states = []
    rows = np.arange(len(query))
    current = query.astype(np.int64)
    for push in actions.T:
        pair = floating(x, delta.reshape(len(x), 2, 2), current)
        change = pair.swapaxes(1, 2).reshape(len(query), 2, 4)[rows, push]
        predicted = current[:, -4:]+change
        states.append(predicted)
        current = np.concatenate((current[:, 4:], predicted), axis=1)
    return np.stack(states, axis=1)


def fixed_path(bank, delta, query, actions, rank):
    """Preserve each local midpoint, but give every transition the same push response."""
    left, right = np.split(delta.astype(np.int64), 2)
    gap = _middle(right)-_middle(left)
    current = query.astype(np.int64)
    states = []
    for push in actions.T:
        pair = bank.branches(current, rank)
        low = (pair.sum(axis=1, dtype=np.int64)-gap)//2
        predicted = current[:, -4:] + low + push[:, None]*gap
        states.append(predicted)
        current = np.concatenate((current[:, 4:], predicted), axis=1)
    return np.stack(states, axis=1)


def encode(a):
    if a.dtype.kind != 'i' or (a < -32768).any() or (a > 32767).any():
        raise ValueError('Sensor record outside int16')
    return b64encode(a.astype('<i2', copy=False).tobytes()).decode('ascii')


def forecast(x, delta, query, actions, rank, guard):
    """Commit every blind forecast before the evaluator obtains the test futures."""
    bank = memory.fit(x, delta)
    packed = bank.forked(query, actions, rank)
    guard()
    # Hold the search key fixed, but still apply the increment for each planned push.
    initial = query[:, None, -4:-2].astype(np.int64)
    pair = bank.branches(query, rank)
    increments = pair[np.arange(len(query))[:, None], actions, :2]
    frozen = initial + increments.cumsum(axis=1, dtype=np.int64)
    pooled = bank.rollout(query, actions, rank, pooled=True)
    guard()
    fixed = fixed_path(bank, delta, query, actions, rank)
    guard()
    # Round the displacement only once at each horizon, using 80 ms = 2/25 second.
    numerator = query[:, None, -2:].astype(np.int64)*2*np.arange(1, STEPS+1)[None, :, None]
    drift = np.sign(numerator)*((np.abs(numerator)+12)//25)
    predictions = dict(packed=packed[:, :, :2], frozen=frozen, no_action=pooled[:, :, :2],
                       hold=np.broadcast_to(initial, frozen.shape), inertia=initial+drift,
                       floating=floating_path(x, delta, query, actions)[:, :, :2],
                       fixed_gap=fixed[:, :, :2])
    digest = sha256(packed.astype('<i8', copy=False).tobytes()).hexdigest()
    return bank, predictions, digest


def score(guess, truth):
    """A body succeeds only if both joints in both futures meet the tolerance."""
    if guess.shape != truth.shape or guess.shape[1:] != (STEPS, 2) or len(guess) % 2:
        raise ValueError('Expected two eight-step paths per body')
    err = (guess.astype(np.int64)-truth.astype(np.int64)).reshape(-1, 2, STEPS, 2)
    passed = (np.abs(err) <= 100).all(axis=(1, 3))
    counts = {'step'+str(i): _count(passed[:, i-1]) for i in (1, 2, 4, 8)}
    counts['path'] = _count(passed.all(axis=1))
    counts['effect'] = _count((np.abs(err[:, 1, -1]-err[:, 0, -1]) <= 100).all(axis=1))
    return counts


def run(study, base, n, rank, guard, trace=None):
    if study != '066' or n < 16 or n % 16:
        raise ValueError('Invalid rollout block')
    guard()
    x, train = history(base, N, 66001)
    single = np.repeat([0, 1], N//2)[:, None]
    delta = measure(base, train, single, 66002)[:, 0]-x[:, -4:]
    guard()
    initial, test = history(base, n//2, 66003)
    query = np.repeat(initial, 2, axis=0)
    actions = plans(base, n)
    bank, guesses, digest = forecast(x, delta, query, actions, rank, guard)
    # The audit reconstructs hold exactly from the saved starting history.
    saved = {method: encode(a) for method, a in guesses.items() if method != 'hold'}
    start = encode(initial)
    guard()
    actual = measure(base, test, actions, 66005, paired=True)
    # Only this diagnostic receives measured history at later steps, strictly lagged.
    guesses['refreshed'] = bank.refreshed(query, actions, actual, rank)[:, :, :2]
    saved['refreshed'] = encode(guesses['refreshed'])
    truth = actual[:, :, :2]
    totals = {g: {} for g in GROUPS[study]}
    for method, guess in guesses.items():
        for group, count in score(guess, truth).items():
            totals[group][method] = count
    result = dict(study=study, base=base, memory=bank.export(), initial=start,
                  actions=np.packbits(actions, axis=1, bitorder='little').tobytes().hex(),
                  observed=encode(truth), predictions=saved, state_digest=digest)
    if trace is not None:
        trace.update({k: v for k, v in result.items() if k != 'memory'})
    return totals, result
