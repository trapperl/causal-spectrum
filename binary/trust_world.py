"""007 replay panels. Keep 006 cases and add disjoint outsider operations."""
from collections import defaultdict
from functools import lru_cache
from operator import index

import numpy as np

import bound_world
from bound_bank import library
from sheet_world import ROWS


_TRAIN = ('wrap_add', 'product_mean')
_TEST = ('median', 'distance')


def groups(phase):
    if phase == 'test':
        return bound_world.GROUPS + _TEST
    if phase in ('train', 'dev'):
        return tuple(g for g in bound_world.GROUPS if g != 'unseen') + _TRAIN
    raise ValueError('Unknown phase')


def _tables(a):
    return set(map(bytes, np.asarray(a, np.uint8).reshape(-1, 64)))


@lru_cache(maxsize=1)
def _pool():
    """Uniform over distinct eligible behaviors in each extra family.

    Reject any exact library result, one-row exception to an old recipe,
    average from 006, or table expressible by another additional operation.
    Index halves because a one-row exception leaves at least one half intact.
    """
    bank, n = library()
    old, raw = bank[:n, None, :], ROWS.T
    left, right = defaultdict(list), defaultdict(list)
    for row in map(bytes, bank[:n]):
        left[row[:32]].append(row[32:])
        right[row[32:]].append(row[:32])

    def near(row):
        a, b = row[:32], row[32:]
        return any(sum(x != y for x, y in zip(half, candidate)) == 1
                   for half, options in ((b, left.get(a, ())), (a, right.get(b, ())))
                   for candidate in options)

    # Pair each raw input with its cyclic successor for all three unordered pairs.
    median = np.sort(np.broadcast_arrays(old, raw, np.roll(raw, -1, axis=0)), axis=0)[1]
    variants = dict(wrap_add=_tables((old + raw) % 4),
                    product_mean=_tables((old * raw) // 3),
                    median=_tables(median),
                    distance=_tables((old.astype(np.int16) - raw) % 4))
    forbidden = _tables(bank) | _tables((old + raw) // 2)
    pools = {}
    for key, candidate in variants.items():
        rows = candidate - forbidden
        for other, values in variants.items():
            if key != other:
                rows -= values
        usable = sorted(row for row in rows if not near(row))
        if not usable:
            raise RuntimeError('No distinct outsider behaviors')
        pools[key] = np.frombuffer(b''.join(usable), dtype=np.uint8).reshape(-1, 64)
    return pools


def make(seed, n, phase):
    """Sample n tasks per group, with 16 demos and 32 more accessible rows.

    The seven baseline training families retain their exact 006 draws.
    Only the test panel includes the original averaging condition. The new
    groups have clean observations and use independent draws with replacement.
    """
    names = groups(phase)
    seed, n = index(seed), index(n)
    baseline = bound_world.make(seed, n)
    if phase != 'test':
        keep = np.repeat(np.array(bound_world.GROUPS) != 'unseen', n)
        baseline = {key: value[keep] for key, value in baseline.items()}

    def rng(part):
        return np.random.default_rng([89300, seed, part])

    pools = _pool()
    truth = np.vstack([pools[key][rng(j).integers(len(pools[key]), size=n)]
                       for j, key in enumerate(names[-2:])])
    rows = np.broadcast_to(np.arange(64, dtype=np.int64), truth.shape)
    tests = rng(2).permuted(rows, axis=1)
    available = np.zeros_like(truth, dtype=bool)
    np.put_along_axis(available, tests[:, :48], True, axis=1)
    extra = dict(truth=truth, observed=truth, demos=tests[:, :16],
                 available=available, order=rng(3).permuted(rows, axis=1))
    return {k: np.vstack((v, extra[k])) for k, v in baseline.items()}
