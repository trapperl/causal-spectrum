"""064. Sensor boundary, controls and evaluation of direct forecasts."""
import numpy as np

from carry_hidden import LOW, HIGH, _motion
from free_control import SENSOR
from glide_scene import stream
from glide_experiment import _count
import pend_discover as plant
import direct_memory as memory


N = 4096
ACTIONS = (-.75, .75)
HORIZONS = (10, 25)
METHODS = ('packed', 'median', 'floating', 'no_action', 'action_only', 'shuffled', 'inertia')
GROUPS = {'064': dict.fromkeys(('joint', 'shoulder', 'elbow', 'left', 'right',
                              'later', 'effect', 'trajectory'), METHODS)}


def comparisons(study):
    if study != '064':
        raise ValueError('Wrong study')
    return 2*N  # Two packed searches, each over both disjoint action banks.


def history(base, n, part):
    """Generate one prefix per independent body. Only digitized observations leave the bench."""
    rng = stream(base, part)
    bodies = rng.uniform(LOW, HIGH, (n, 5))
    drive = np.repeat(rng.integers(-8, 9, (n, 8))*.25, 6, axis=1)
    x = _motion(bodies, drive)
    readings = x[:, 35::4]+rng.normal(size=(n, 4, 4))*SENSOR
    digital = np.rint(readings*1000).astype(np.int32).reshape(n, 16)
    return digital, (bodies, x[:, -1])


def outcomes(base, state, last, commands, part):
    """Observe the change from the last reading after 10 and 25 further steps."""
    bodies, z = state
    rng = stream(base, part)
    bits = []
    for t in range(1, HORIZONS[-1]+1):
        z = plant.step(bodies[:, 2:], bodies[:, :2], z, commands)
        if t in HORIZONS:
            noise = rng.normal(size=last.shape)*SENSOR[:2]
            if not np.isfinite(z).all():
                raise ValueError('Nonfinite pendulum state')
            bits.append(np.rint((z[:, :2]+noise)*1000).astype(np.int32) > last)
    return np.stack(bits, axis=1)


def floating(x, y, query):
    """Same digitized input and votes. Replace Hamming distance by standardized Euclidean."""
    scale = x.std(axis=0)
    a, b = x/scale, query/scale
    cost = (a*a).sum(1)-2.*(b@a.T)
    return memory.vote(cost, y)


def forecast(x, y, query, permutations, rank):
    """Every forecaster gets observations, training actions and the associated outcomes only."""
    bank = memory.fit(x, y)
    d = memory.distance(bank, query, rank)
    single = memory.fit(x, y, cuts=1)
    median = memory.distance(single, query, rank)
    shuffled = np.concatenate([v[p] for v, p in zip(np.split(y, 2), permutations, strict=True)])
    guessed = memory.vote(d, y)
    prior = np.stack([2*v.sum(0) > len(v) for v in np.split(y, 2)], axis=1)
    # The pooled estimate cannot change with the proposed motor command.
    pooled = memory.nearest(d, y)
    return bank, dict(
        packed=guessed, median=memory.vote(median, y), floating=floating(x, y, query),
        no_action=np.repeat(pooled[:, :, None], 2, axis=2),
        action_only=np.broadcast_to(prior, guessed.shape), shuffled=memory.vote(d, shuffled),
        inertia=np.broadcast_to((query[:, -2:] > 0)[:, None, None, :], guessed.shape))


def score(pred, truth):
    if pred.shape != truth.shape or pred.shape[1:] != (2, 2, 2):
        raise ValueError('Expected two horizons, two actions and two channels')
    ok = pred == truth
    near = ok[:, 0]
    return dict(joint=near.all((1, 2)), shoulder=near[:, :, 0].all(1),
                elbow=near[:, :, 1].all(1), left=near[:, 0].all(1), right=near[:, 1].all(1),
                later=ok[:, 1].all((1, 2)), effect=(near[:, 0] == near[:, 1]).all(1),
                trajectory=ok.all((1, 2, 3)))


def encode(bits):
    return np.packbits(bits.reshape(-1, 8), axis=1, bitorder='little').tobytes().hex()


def run(study, base, n, rank, guard, trace=None):
    if study != '064' or n < 16 or n % 16:
        raise ValueError('Invalid future prediction block')
    guard()
    # Randomization by independent row order. Each training body gets only one action.
    x, train = history(base, N, 64001)
    y = outcomes(base, train, x[:, -4:-2], np.repeat(ACTIONS, N//2), 64002)
    guard()
    query, test = history(base, n, 64003)
    rng = stream(base, 64004)
    permutations = [rng.permutation(N//2) for _ in ACTIONS]
    bank, guesses = forecast(x, y, query, permutations, rank)
    guard()
    # Both interventions fork at the same state with common observation noise.
    truth = np.stack([outcomes(base, test, query[:, -4:-2], u, 64005) for u in ACTIONS], axis=2)
    totals, rows = ({g: {} for g in GROUPS[study]} for _ in range(2))
    for name, pred in guesses.items():
        for key, values in score(pred, truth).items():
            totals[key][name] = _count(values)
            rows[key][name] = ''.join('1' if v else '0' for v in values)
    result = dict(study=study, base=base, memory=bank.export(), examples=query[:8].tolist(),
                  observed=encode(truth), predictions={k: encode(v) for k, v in guesses.items()},
                  outcomes=rows)
    if trace is not None:
        trace.update(observed=result['observed'], predictions=result['predictions'],
                     outcomes=rows, queries=query)
    return totals, result
