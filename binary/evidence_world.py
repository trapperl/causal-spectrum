"""Anonymous measurements of a fixed three-bit state, for simulation only."""
from itertools import combinations

import numpy as np


def table(seed):
    """Rows are 4*V + 2*A + T. Sensor identities and polarities stay fixed."""
    rng = np.random.default_rng([88001, seed])
    states = ((np.arange(8)[:, None] & [4, 2, 1]) != 0).astype(np.uint8)
    pairs, gates = [], []
    for a, b in combinations(range(3), 2):
        x, y = states[:, a], states[:, b]
        if rng.integers(2):
            x, y = y, x
        pairs.append(x ^ y)
        # Exactly one of the two gates distinguishes a state from its complement.
        gates.extend([x & y, (1-x) & y])
    cols = np.r_[rng.permutation(3), 3+rng.permutation(6)]
    return np.column_stack(pairs + gates)[:, cols] ^ rng.integers(2, size=9, dtype=np.uint8)


def _signals(seed, factors):
    f = np.asarray(factors)
    if f.ndim != 2 or f.shape[1] != 3 or not ((f == 0) | (f == 1)).all():
        raise ValueError('Expected rows of three bits')
    return table(seed)[f.astype(np.uint8) @ [4, 2, 1]]


def panel(seed, factors, split):
    """Three exact pair readings and one exact random gate. Missing values are -1."""
    signals = _signals(seed, factors)
    rng = np.random.default_rng([88002, seed, split])
    gate = rng.integers(3, 9, len(signals))
    result = np.full(signals.shape, -1, np.int8)
    result[:, :3] = signals[:, :3]
    rows = np.arange(len(signals))
    result[rows, gate] = signals[rows, gate]
    return result


def paid(seed, factors, split, noise=10, stuck=False):
    """Potential readings [episode, sensor, repeat]. Reveal queried entries only.

    Shared draws couple noise levels. A stuck sensor repeats its first error
    or correct response within an episode, independently of the other sensors.
    """
    if (isinstance(noise, bool) or not isinstance(noise, (int, np.integer))
            or not 0 <= noise <= 100):
        raise ValueError('Expected a whole percentage from 0 to 100')
    signals = _signals(seed, factors)
    rng = np.random.default_rng([88003, seed, split])
    flips = rng.integers(100, size=(*signals.shape, 9)) < noise
    if stuck:
        flips = np.broadcast_to(flips[:, :, :1], flips.shape)
    return signals[:, :, None] ^ flips
