"""062. Estimate five hidden pendulum properties from a labeled response library.

Only bank(), observe() and the held-out evaluator simulate motion. The inference
path uses measured responses, training labels and integer candidate distances.
"""
from dataclasses import dataclass

import numpy as np

from free_control import DOWN, SENSOR
from glide_experiment import _count
from glide_scene import stream
import pend_discover as plant


BANK, STEPS, NEIGHBORS = 4096, 48, 16
LOW = np.array([.260, .195, .05, .10, .04])
HIGH = np.array([.540, .405, .85, .46, .16])
PROPERTIES = ('upper', 'lower', 'mass', 'shoulder_drag', 'elbow_drag')
METRICS = ('all', *PROPERTIES, 'forecast')
TOLERANCE = .15*(HIGH-LOW)
FIXED = (0, 1, 2, 3)

# Equal duration, torque magnitude and net impulse. No pair is identical up
# to a sign flip, which would be redundant for a noiseless hanging start.
_PATTERNS = ('++++----', '--++--++', '+--++--+', '-+-+-+-+',
             '++-+--+-', '---+-+++', '+--+-++-', '-++--+-+',
             '++--+--+', '--++++--', '+---+++-', '--+--+++',
             '+++----+', '-+++--+-', '++---+-+', '-+--+-++')
PULSES = np.repeat([[1.5 if c == '+' else -1.5 for c in row] for row in _PATTERNS],
                   6, axis=1)
# An independent, non-periodic input on a different switching grid.
HELD_OUT = np.repeat([1., -1.25, .5, 1.5, -.75, -1., 1.25, -.5, 1., -1.5],
                     [5, 3, 7, 4, 6, 5, 3, 4, 6, 5])

METHODS = ('binary', 'continuous', 'shuffled', 'prior')
GROUPS = {'062': {prefix+m: METHODS for prefix in ('one_', '') for m in METRICS}}
BUDGETS = {'four': '', 'one': 'one_'}
for _name in ('all', 'forecast'):
    GROUPS['062']['budget_'+_name] = tuple(BUDGETS)


@dataclass(frozen=True)
class Library:
    labels: np.ndarray
    continuous: np.ndarray
    binary: np.ndarray
    center: np.ndarray
    scale: np.ndarray


def _motion(bodies, commands):
    """Simulator side. Each command program starts at rest, hanging down."""
    n = len(bodies)
    if bodies.shape != (n, 5) or commands.shape != (n, STEPS):
        raise ValueError('Expected five properties and one pulse per body')
    z = np.broadcast_to(DOWN, (n, 4))
    history = np.empty((n, STEPS, 4))
    for tick, u in enumerate(commands.T):
        z = plant.step(bodies[:, 2:], bodies[:, :2], z, u)
        history[:, tick] = z
    if not np.isfinite(history).all():
        raise ValueError('Nonfinite simulated observations')
    return history


def _readings(obs):
    if obs.shape != (len(obs), STEPS, 4) or not np.isfinite(obs).all():
        raise ValueError('Expected complete finite pulse readings')
    return obs[:, 3::4].reshape(len(obs), -1)


def bank(base, guard=lambda: None, *, size=BANK):
    """Training only. Each row is one independent labeled continuous draw."""
    if size < NEIGHBORS:
        raise ValueError('Too few library members')
    labels = stream(base, 62001).uniform(LOW, HIGH, (size, 5))
    raw = []
    for j, u in enumerate(PULSES):
        guard()
        history = _motion(labels, np.broadcast_to(u, (size, STEPS)))
        noise = stream(base, 62100+j).normal(size=history.shape)*SENSOR
        raw.append(_readings(history+noise))
    samples = np.stack(raw)
    center = np.median(samples, axis=1)
    scale = samples.std(axis=1)
    if np.any(scale <= 0.):
        raise ValueError('Degenerate training response')
    return Library(labels, (samples-center[:, None])/scale[:, None],
                   (samples >= center[:, None]).astype(np.int8), center, scale)


def targets(base, n):
    return stream(base, 62002).uniform(LOW, HIGH, (n, 5))


def _check(ids, n):
    if (ids.shape != (n,) or ids.dtype.kind not in 'iu' or not len(ids)
            or np.any(ids < 0) or np.any(ids >= len(PULSES))):
        raise ValueError('Expected one legal pulse index per target')


def observe(base, truth, ids):
    """Expose only selected responses. Noise is paired by block, target and pulse."""
    ids = np.asarray(ids)
    _check(ids, len(truth))
    history = _motion(truth, PULSES[ids])
    for j in np.unique(ids):
        noise = stream(base, 62200+int(j)).normal(size=history.shape)
        history[ids == j] += noise[ids == j]*SENSOR
    return history


def encoded(library, ids, obs, mode):
    """Return 12 time samples times four channels, in chronological order."""
    ids = np.asarray(ids)
    _check(ids, len(obs))
    delta = _readings(obs)-library.center[ids]
    if mode == 'binary':
        return (delta >= 0.).astype(np.int8)
    if mode == 'continuous':
        return delta/library.scale[ids]
    raise ValueError('Unknown encoding')


def distances(library, ids, obs, rank, mode='continuous'):
    ids = np.asarray(ids)
    query = encoded(library, ids, obs, mode)
    table = library.binary if mode == 'binary' else library.continuous
    # Each batch fits in 16 x 4096 x 48 signed int64 cells per operand.
    return np.concatenate([rank(table[ids[i:i+16]], query[i:i+16])
                           for i in range(0, len(ids), 16)])


def estimate(labels, costs):
    """Pool nearest training labels, weighting by inverse squared distance."""
    if (costs.ndim != 2 or labels.shape != (costs.shape[1], 5) or costs.shape[1] < NEIGHBORS
            or np.any(costs < 0) or not np.isfinite(costs).all()):
        raise ValueError('Expected nonnegative distances to a complete library')
    chosen = np.argsort(costs, axis=1, kind='stable')[:, :NEIGHBORS]
    weights = 1./(1.+np.take_along_axis(costs, chosen, axis=1))
    return (labels[chosen]*weights[..., None]).sum(1)/weights.sum(1, keepdims=True)


def metrics(truth, pred):
    """Evaluator only. Test physical estimates and a withheld intervention."""
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError('Invalid held-out predictions')
    correct = abs(truth-pred) <= TOLERANCE
    u = np.broadcast_to(HELD_OUT, (len(truth), STEPS))
    actual = _motion(truth, u)[:, :, 2:]
    forecast = _motion(pred, u)[:, :, 2:]
    passed = ((actual-forecast)**2).sum(1) <= .10**2*(actual**2).sum(1)
    return {'all': correct.all(1), **dict(zip(PROPERTIES, correct.T)), 'forecast': passed.all(1)}


def comparisons(study):
    if study != '062':
        raise ValueError('Unknown hidden-property study')
    return len(FIXED)*2*BANK


def run(study, base, n, rank, guard, trace=None):
    if study != '062' or n < 16 or n % 16:
        raise ValueError('Expected complete 062 blocks')
    library = bank(base, guard)
    truth = targets(base, n)
    # Shuffle only labels, leaving responses and their training thresholds intact.
    wrong = library.labels[stream(base, 62003).permutation(BANK)]
    costs = {mode: np.zeros((n, BANK), dtype=np.int64) for mode in METHODS[:2]}
    guesses = {}
    for tick, pulse in enumerate(FIXED):
        guard()
        ids = np.full(n, pulse)
        obs = observe(base, truth, ids)
        for mode in costs:
            costs[mode] += distances(library, ids, obs, rank, mode)
        if tick in (0, len(FIXED)-1):
            prefix = 'one_' if tick == 0 else ''
            guesses[prefix] = {k: estimate(library.labels, v) for k, v in costs.items()}
            guesses[prefix]['shuffled'] = estimate(wrong, costs['binary'])
            guesses[prefix]['prior'] = np.broadcast_to((HIGH+LOW)/2, (n, 5))
    # All guesses are frozen before examining truth or the novel response.
    totals = {g: {} for g in GROUPS[study]}
    outcomes = {g: {} for g in GROUPS[study]}
    examples = {}
    for prefix, policies in guesses.items():
        for method, pred in policies.items():
            for key, values in metrics(truth, pred).items():
                totals[prefix+key][method] = _count(values)
                outcomes[prefix+key][method] = ''.join('1' if v else '0' for v in values)
            examples[prefix+method] = pred[:8].tolist()
    # Reuse the same binary trials, paired by target, to compare pulse budgets.
    for key in ('all', 'forecast'):
        for name, prefix in BUDGETS.items():
            totals['budget_'+key][name] = totals[prefix+key]['binary']
            outcomes['budget_'+key][name] = outcomes[prefix+key]['binary']
    model = dict(study=study, base=base, size=BANK, neighbors=NEIGHBORS,
                 properties=list(PROPERTIES), pulses=list(FIXED),
                 center=library.center[list(FIXED)].tolist(),
                 scale=library.scale[list(FIXED)].tolist(),
                 truth=truth[:8].tolist(), predictions=examples, outcomes=outcomes)
    if trace is not None:
        trace.update(truth=truth, predictions=guesses)
    return totals, model
