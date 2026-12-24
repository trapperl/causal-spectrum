"""129. Synthetic paired directions, calibration boards and a private forecast.

The evaluator owns the hidden links, forecast start and future commands.
The learner sees only the permitted observations and proposed questions.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

import numpy as np


N, HORIZON, GRAINS = 24, 16, 144
SEEDS = dict(smoke=15900129, stress=15900130, decoder=17900129,
             ranker=17900130, validation=19900129, familiar=22900000,
             transfer=22900001)


@dataclass(frozen=True)
class Episode:
    labels: np.ndarray     # [B, y, x, command], true means positive direction
    boards: np.ndarray     # [B, 5, y, x], fifth reserved for completion training
    bits: np.ndarray       # [B, 5], commands for boards
    start: np.ndarray      # [B, y, x]
    commands: np.ndarray   # [B, HORIZON]


def _lines():
    """A uniform index gives a fair parity and a uniform six of twelve."""
    choices = np.array(list(combinations(range(N//2), 6)))
    even = np.zeros((len(choices), N), bool)
    np.put_along_axis(even, 2*choices, True, axis=1)
    lines = np.concatenate((even, np.roll(even, 1, axis=1)))
    lines.setflags(write=False)
    return lines


LINES = _lines()


def _filters():
    """Precompute three toroidal [1,2,1] convolution powers."""
    kernel, filters = np.eye(N), []
    for i in range(1, 9):
        kernel = 2*kernel + np.roll(kernel, 1, axis=1) + np.roll(kernel, -1, axis=1)
        if i in (3, 5, 8):
            filters.append(kernel)
    result = np.stack(filters)
    result.setflags(write=False)
    return result


FILTERS = _filters()


def _smooth(rng, batch):
    """Smooth independent Gaussian noise on the torus, then split at the median."""
    z = rng.standard_normal((batch, N, N))
    kernel = FILTERS[rng.integers(len(FILTERS), size=batch)]
    field = kernel @ z @ kernel
    return field > np.median(field, axis=(1, 2), keepdims=True)


def _voronoi(rng, batch):
    """Eight distinct seeds. Ties use the earliest seed in the random order."""
    sites = np.broadcast_to(np.arange(N*N, dtype=np.int16), (batch, N*N))
    seeds = rng.permuted(sites, axis=1)[:, :8, None, None]
    y, x = np.indices((N, N), dtype=np.int16)
    def distance(d):
        return np.minimum(d, N-d)**2
    square = distance(abs(y-seeds//N)) + distance(abs(x-seeds % N))
    return square.argmin(axis=1) < 4


def _hidden(rng, batch, transfer):
    base = _smooth(rng, batch)
    flip = rng.integers(2, size=(batch, 1, 1)).astype(bool)
    if transfer:
        mask = _voronoi(rng, batch)
    else:
        local = rng.integers(4, size=(batch, 1, 1)) != 0
        mask = local & _smooth(rng, batch)
    return np.stack((base, base ^ flip ^ mask), axis=-1)


def _boards(rng, batch):
    bits = np.empty((batch, 5), dtype=np.int64)
    bits[:, :4] = (0, 0, 1, 1)
    bits[:, 4] = rng.integers(2, size=batch)
    lines = LINES[rng.integers(len(LINES), size=(batch, 5, N))]
    boards = np.where(bits[..., None, None], lines.swapaxes(2, 3), lines)
    return boards, bits


def _forecasts(rng, shape):
    template = np.broadcast_to(np.arange(N*N) < GRAINS, (*shape, N*N))
    start = rng.permuted(template, axis=-1).reshape(*shape, N, N)
    commands = rng.integers(2, size=(*shape, HORIZON), dtype=np.int64)
    return start, commands


def futures(split, index, batch):
    """Four extra private rollouts, reserved for training the question ranker."""
    if split not in ('ranker', 'smoke') or index < 0 or batch < 1:
        raise ValueError('Expected a ranker or smoke batch')
    return _forecasts(np.random.default_rng([SEEDS[split], index, 3]), (batch, 4))


def episode(split, index, batch):
    """Keep the inputs and forecast independent of hidden-generator draw counts."""
    if index < 0 or batch < 1:
        raise ValueError('Expected a nonnegative batch index and a positive batch size')
    hidden, probes, future = (np.random.default_rng([SEEDS[split], index, k]) for k in range(3))
    labels = _hidden(hidden, batch, split in ('transfer', 'stress'))
    boards, bits = _boards(probes, batch)
    start, commands = _forecasts(future, (batch,))
    return Episode(labels, boards, bits, start, commands)


def signature():
    e = episode('smoke', 0, 16)
    digest = sha256()
    for a in (e.labels, e.boards, e.bits, e.start, e.commands, *futures('smoke', 0, 16)):
        digest.update(a.astype('<i8' if a.dtype.kind == 'i' else 'u1', copy=False).tobytes())
    return digest.hexdigest()
