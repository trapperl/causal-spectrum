"""065. Predict signed angle changes from sensor histories and proposed pushes."""
from base64 import b64encode

import numpy as np

from direct_control import ACTIONS, HORIZONS, N, history
from direct_memory import distance
from free_control import SENSOR
from glide_experiment import _count
from glide_scene import stream
import pend_discover as plant
import travel_memory as memory


METHODS = ('packed', 'direction_only', 'fixed_gap', 'median', 'floating', 'no_action',
           'action_only', 'shuffled', 'inertia')
GROUPS = {'065': dict.fromkeys(('joint', 'later', 'trajectory', 'response', 'direction'), METHODS)}


def comparisons(study):
    if study != '065':
        raise ValueError('Unknown study')
    return 2*N


def displacements(base, state, last, commands, part):
    """Bench only. Read the unwrapped angles with the same sensor convention as 064."""
    bodies, z = state
    rng = stream(base, part)
    changes = []
    for t in range(1, HORIZONS[-1]+1):
        z = plant.step(bodies[:, 2:], bodies[:, :2], z, commands)
        if t in HORIZONS:
            if not np.isfinite(z).all():
                raise ValueError('Nonfinite pendulum state')
            noise = rng.normal(size=last.shape)*SENSOR[:2]
            delta = np.rint((z[:, :2]+noise)*1000) - last
            if (np.abs(delta) > 32767).any():
                raise ValueError('Displacement outside recording range')
            changes.append(delta.astype(np.int16))
    return np.stack(changes, axis=1)


def _middle(x):
    # An even sample uses the lower central observation. No interpolation.
    k = (len(x)-1)//2
    return np.partition(x, k, axis=0)[k]


def typical(y, signs):
    """Give the direction predictor a typical displacement for its predicted sign."""
    result = np.empty(signs.shape, dtype=y.dtype)
    for a, bank in enumerate(np.split(y, 2)):
        for h, j in np.ndindex(2, 2):
            sample = bank[:, h, j]
            for positive in (False, True):
                use = signs[:, h, a, j] == positive
                if use.any():
                    # Every forecast sign must occur among the corresponding training labels.
                    result[use, h, a, j] = _middle(sample[(sample > 0) == positive])
    return result


def inertia(query):
    """Constant speed for 1/5 and 1/2 second. Round ties away from zero."""
    v = query[:, -2:].astype(np.int64)[:, None, :]
    denom = np.array([5, 2])[None, :, None]
    delta = np.sign(v)*((np.abs(v)+denom//2)//denom)
    return np.repeat(delta[:, :, None], 2, axis=2)


def fixed_gap(pred, prior):
    """Keep each forecast midpoint within half a mrad, use one shared action gap."""
    gap = prior[:, 1].astype(np.int64)-prior[:, 0]
    left = (pred.sum(axis=2, dtype=np.int64)-gap)//2
    return np.stack([left, left+gap], axis=2)


def floating(x, y, query):
    """Replace only the distance rule, as in 064."""
    scale = x.std(axis=0)
    if (scale == 0).any():
        raise ValueError('A constant training coordinate cannot be standardized')
    a, b = x/scale, query/scale
    cost = (a*a).sum(1)-2.*(b@a.T)
    return memory.vote(cost, y)


def forecast(x, y, query, permutations, rank):
    """Only measured integers, training labels, shuffle indices and search accounting."""
    bank = memory.fit(x, y)
    cost = distance(bank, query, rank)
    pred = memory.vote(cost, y)
    one = distance(memory.fit(x, y, cuts=1), query, rank)
    shuffled = np.concatenate([v[p] for v, p in zip(np.split(y, 2), permutations, strict=True)])
    prior = np.stack([_middle(v) for v in np.split(y, 2)], axis=1)
    pooled = memory.nearest(cost, y)
    return bank, dict(
        packed=pred, direction_only=typical(y, pred > 0), fixed_gap=fixed_gap(pred, prior),
        median=memory.vote(one, y),
        floating=floating(x, y, query), no_action=np.repeat(pooled[:, :, None], 2, axis=2),
        action_only=np.broadcast_to(prior, pred.shape), shuffled=memory.vote(cost, shuffled),
        inertia=inertia(query))


def score(pred, truth):
    if pred.shape != truth.shape or pred.shape[1:] != (2, 2, 2):
        raise ValueError('Expected two horizons, two actions and two joints')
    err = pred.astype(np.int64)-truth.astype(np.int64)
    joint = (np.abs(err[:, 0]) <= 100).all((1, 2))
    later = (np.abs(err[:, 1]) <= 200).all((1, 2))
    gap = err[:, 0, 1]-err[:, 0, 0]
    return dict(joint=joint, later=later, trajectory=joint & later,
                response=(np.abs(gap) <= 100).all(1),
                direction=((pred[:, 0] > 0) == (truth[:, 0] > 0)).all((1, 2)))


def encode(a):
    if (a.ndim != 4 or a.shape[1:] != (2, 2, 2) or a.dtype.kind != 'i'
            or (a < -32768).any() or (a > 32767).any()):
        raise ValueError('Expected eight signed 16-bit displacements per body')
    return b64encode(a.astype('<i2', copy=False).tobytes()).decode('ascii')


def run(study, base, n, rank, guard, trace=None):
    if study != '065' or n < 16 or n % 16:
        raise ValueError('Invalid displacement block')
    guard()
    x, train = history(base, N, 65001)
    y = displacements(base, train, x[:, -4:-2], np.repeat(ACTIONS, N//2), 65002)
    guard()
    query, test = history(base, n, 65003)
    rng = stream(base, 65004)
    permutations = [rng.permutation(N//2) for _ in ACTIONS]
    bank, guesses = forecast(x, y, query, permutations, rank)
    # Commit all forecasts to immutable strings before simulating either test intervention.
    predictions = {k: encode(v) for k, v in guesses.items()}
    guard()
    truth = np.stack([displacements(base, test, query[:, -4:-2], u, 65005)
                      for u in ACTIONS], axis=2)
    totals = {g: {} for g in GROUPS[study]}
    for name, pred in guesses.items():
        for key, values in score(pred, truth).items():
            totals[key][name] = _count(values)
    result = dict(study=study, base=base, memory=bank.export(), examples=query[:8].tolist(),
                  observed=encode(truth), predictions=predictions)
    if trace is not None:
        trace.update(observed=result['observed'], predictions=predictions, queries=query)
    return totals, result
