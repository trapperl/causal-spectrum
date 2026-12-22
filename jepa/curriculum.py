"""A selector task and matched training orders on the four-switch world."""
from functools import lru_cache
from itertools import permutations

import numpy as np

from .model import DIM, norm_backward, normalize
from .relay import PAIRS, Relay, _accumulate
from .train import BATCH
from .world import BASE, OFFSETS, STATES, nuisance, render, split_layouts


def reserved(s, a, b):
    # Withhold one output in both branch orders. Each display occurs twice
    # as selector, twice as a candidate and twice as the unused fourth lamp.
    other = 6 - s - a - b
    return (s + {1: 0, 2: 2, 3: 1}[(other - s) % 4]) % 4


TRIPLES = tuple(permutations(range(4), 3))
TEST_PATHS = np.array([(s, a, b, reserved(s, a, b)) for s, a, b in TRIPLES])
TRAIN_PATHS = np.array([(s, a, b, k) for s, a, b in TRIPLES
                        for k in range(4) if k != reserved(s, a, b)])
SCHEDULES = ('easy_first', 'hard_first', 'shuffled', 'direct')
CHECKPOINTS = (160, 320)


def outcomes(signs, paths):
    s, a, b, _ = paths.T
    return np.where(signs[:, s] > 0, signs[:, a], signs[:, b])


def test_layouts():
    codes = np.random.default_rng(104729).permutation(16**4)[640:768]
    return (codes[:, None] // (16 ** np.arange(4))) % 16


def orders(seed):
    ids = np.arange(320)
    hard = np.r_[ids[80:160], ids[:80], ids[160:]]
    shuffled = ids.copy()
    np.random.default_rng(seed + 80900).shuffle(shuffled[:160])
    return dict(easy_first=ids, hard_first=hard, shuffled=shuffled, direct=ids.copy())


@lru_cache(maxsize=1)
def _layouts():
    return split_layouts()['train']


def batch(seed, index, balanced=False):
    """Build a reproducible batch by ID, independent of when the model sees it."""
    if not 0 <= index < 320:
        raise ValueError('Batch index must be between 0 and 319')
    # Reuse the same paths in the two early blocks. Scenery is independent.
    route_id = index - 80 if 80 <= index < 160 else index
    sampler = np.random.default_rng([seed, 81000, route_id])
    left, right = PAIRS[sampler.integers(len(PAIRS))]
    mask = ((TRAIN_PATHS[:, 1] == left) & (TRAIN_PATHS[:, 2] == right)
            | (TRAIN_PATHS[:, 1] == right) & (TRAIN_PATHS[:, 2] == left))
    possible = TRAIN_PATHS[mask].reshape(4, 3, 4)
    paths = possible[np.arange(4), sampler.integers(3, size=4)]
    rng = np.random.default_rng([seed, 82000, index])
    layouts = _layouts()
    chosen = layouts[rng.integers(len(layouts), size=BATCH)]
    texture, timing = nuisance(rng, BATCH)
    states = STATES
    if index < 160 and not balanced:
        agree = STATES[:, left] == STATES[:, right]
        states = STATES[agree if index < 80 else ~agree]
    signs = rng.permutation(np.tile(states, (BATCH // len(states), 1)))
    history, _ = render(chosen, texture, timing, signs)
    effect = outcomes(signs, paths)
    lamps = BASE + 16 * (chosen // 4) + chosen % 4
    pixels = lamps[:, paths[:, 3], None] + OFFSETS
    future = np.repeat(history[:, -1:, :], len(paths), axis=1)
    future[np.arange(BATCH)[:, None, None], np.arange(len(paths))[None, :, None],
           pixels] += effect[:, :, None]
    return history, future, paths


class Selector(Relay):
    """Action heads only. The encoder and teacher remain external and frozen."""
    def __init__(self, seed):
        super().__init__(seed)
        for name in self.teacher:
            del self.params[name], self.m[name], self.v[name]
        self.teacher = {}

    def _forward(self, z, paths):
        p = self.params
        s, a, b, k = paths.T
        reads = np.tanh(z @ p['u'] + p['d'])
        gate = np.sqrt(np.float32(DIM)) * reads[s]
        h = 0.5 * ((1 + gate) * reads[a] + (1 - gate) * reads[b])
        pred, length = normalize(h @ p['q'][k] + p['e'][k])
        return pred, (length, h, gate, reads)

    def predict_paths(self, z, paths):
        return self._forward(z, paths)[0].swapaxes(0, 1)

    def head_grad(self, z, target, paths, objective=None):
        p = self.params
        s, a, b, k = paths.T
        pred, (length, h, gate, reads) = self._forward(z, paths)
        if objective is None:
            diff = pred - target.swapaxes(0, 1)
            n = len(paths) * len(z)
            loss = np.sum(diff * diff) / n
            upstream = (2.0 / n) * diff
        else:
            # Custom objectives consume path-major arrays and return dL/dpred.
            loss, upstream = objective(pred, target.swapaxes(0, 1))
        dy = norm_backward(upstream, pred, length)
        grad = {key: np.zeros_like(v) for key, v in p.items()}
        _accumulate(grad['q'], k, h.swapaxes(1, 2) @ dy)
        _accumulate(grad['e'], k, dy.sum(1, keepdims=True))
        dh = 0.5 * (dy @ p['q'][k].swapaxes(1, 2))
        dr = np.zeros_like(reads)
        _accumulate(dr, a, dh * (1 + gate))
        _accumulate(dr, b, dh * (1 - gate))
        _accumulate(dr, s, dh * (reads[a] - reads[b]) * np.sqrt(np.float32(DIM)))
        dt = dr * (1 - reads * reads)
        grad['u'] = z.T @ dt
        grad['d'] = dt.sum(1, keepdims=True)
        dz = (dt @ p['u'].swapaxes(1, 2)).sum(0)
        return float(loss), grad, dz
