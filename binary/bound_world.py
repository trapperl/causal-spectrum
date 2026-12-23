"""Matched spreadsheet cases for 006, with one fixed reading per row.

Family identities and clean output tables belong to the evaluator. A learner
may inspect the demo values and request only rows marked available.
"""
from functools import lru_cache
from operator import index

import numpy as np

from bound_bank import library
from sheet_world import ROWS


GROUPS = ('known', 'composed', 'bad_demo', 'noisy', 'exception', 'unseen', 'twin_a', 'twin_b')


@lru_cache(maxsize=1)
def _inventory():
    bank, _ = library()
    # Neighboring distinct behaviors in each sorted tier frequently agree
    # over most inputs. Include only pairs with 48 or more common responses.
    distances = (bank[:-1] != bank[1:]).sum(axis=1)
    pairs = np.flatnonzero((distances >= 1) & (distances <= 16))
    return frozenset(map(bytes, bank)), pairs


def _outside(rng, n, exception):
    """Reject any changed behavior that the full bank can already represent."""
    bank, old = library()
    known, _ = _inventory()
    out = np.empty((n, 64), dtype=np.uint8)
    ids = np.arange(n)
    for _ in range(64):
        count = len(ids)
        draw = bank[rng.integers(old, size=count)]
        if exception:
            # The exception may be in the demo, available later, or hidden.
            pos = np.arange(count), rng.integers(64, size=count)
            draw[pos] = (draw[pos] + rng.integers(1, 4, size=count)) % 4
        else:
            raw = ROWS.T[rng.integers(3, size=count)]
            draw = (draw + raw)//2
        keep = np.fromiter((bytes(row) not in known for row in draw), bool, count)
        out[ids[keep]] = draw[keep]
        ids = ids[~keep]
        if not len(ids):
            return out
    raise RuntimeError('Out-of-library sampling exhausted')


def make(seed, n):
    """Draw n workbooks per condition. The last two groups form matched pairs."""
    seed, n = index(seed), index(n)
    if n <= 0 or seed < 0:
        raise ValueError('Expected a nonnegative seed and positive sample count')

    def rng(part):
        return np.random.default_rng([89200, seed, part])

    bank, old = library()
    _, pairs = _inventory()
    truth = np.empty((len(GROUPS)*n, 64), dtype=np.uint8)
    known, composed, bad, noisy, exception, unseen, a, b = np.split(truth, len(GROUPS))
    known[:] = bank[rng(0).integers(old, size=n)]
    composed[:] = bank[rng(1).integers(old, len(bank), size=n)]
    bad[:] = bank[rng(2).integers(old, size=n)]
    noisy[:] = bank[rng(3).integers(old, len(bank), size=n)]
    exception[:] = _outside(rng(4), n, True)
    unseen[:] = _outside(rng(5), n, False)
    left = rng(6).choice(pairs, size=n)
    side = rng(7).integers(2, size=n)
    a[:] = bank[left + side]
    b[:] = bank[left + 1 - side]

    pool = np.broadcast_to(np.arange(64, dtype=np.int64), truth.shape)
    tests = rng(8).permuted(pool, axis=1)
    order = rng(9).permuted(pool, axis=1)
    # Stable partition of a uniformly shuffled list gives a uniform order
    # within the rows where both twins agree. Keep priority independent.
    first = tests[-2*n:-n]
    differ = np.take_along_axis(a != b, first, axis=1)
    first[:] = np.take_along_axis(first, differ.argsort(axis=1, kind='stable'), axis=1)
    tests[-n:] = first
    order[-n:] = order[-2*n:-n]
    demos = tests[:, :16].copy()
    available = np.zeros_like(truth, dtype=bool)
    np.put_along_axis(available, tests[:, :48], True, axis=1)

    observed = truth.copy()
    i = np.arange(n)
    pos = i+2*n, demos[i+2*n, rng(10).integers(16, size=n)]
    observed[pos] = (observed[pos]+rng(11).integers(1, 4, size=n)) % 4
    flipped = rng(12).integers(10, size=noisy.shape) == 0
    offsets = rng(13).integers(1, 4, size=noisy.shape)
    observed[3*n:4*n] = (noisy + flipped*offsets) % 4
    return dict(truth=truth, observed=observed, demos=demos, available=available, order=order)
