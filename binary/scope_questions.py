"""114 learner. Find a contradiction before asking for one more transition."""
import numpy as np

import scope_buckets as buckets
import scope_design as design
from scope_stencil import WINDOW


N = design.N


def candidates(x, y):
    """One row per possible displacement, one column per origin.

    While a grain is present, it leaves iff its destination changes from
    empty to occupied. A second proposal there would cancel both moves.
    Pack eight time samples into one byte. Ignore scenes without a grain
    at this origin. A surviving offset is possible, not necessarily true.
    """
    if x.shape != y.shape or x.ndim != 3 or x.shape[1:] != (N, N) or not 1 <= len(x) <= 8:
        raise ValueError('Expected one to eight transitions on the same layout')

    def pack(flags):
        return np.packbits(flags, axis=0)[0]

    present = pack(x == 1)
    left = pack((x == 1) & (y == 0))
    filled = pack((x == 0) & (y == 1))
    possible = np.empty((len(WINDOW), N*N), bool)
    for i, (dy, dx) in enumerate(WINDOW):
        arrivals = np.roll(filled, (-dy, -dx), axis=(0, 1))
        possible[i] = ((arrivals & present) == left).ravel()
    return possible


def choose(possible, occupied, rng):
    """Use singleton sites to certify directions. Seek evidence outside them."""
    size = possible.sum(0)
    if size.min() == 0:
        raise ValueError('Evidence contradicts the fixed-link window')
    known = possible[:, size == 1].any(1)
    suspect = ~possible[known].any(0) & occupied
    # With no certified direction, only observed sites are eligible.
    passive = tuple(d for d, keep in zip(WINDOW, known, strict=True) if keep)
    site = random_site = pooled = None
    if suspect.any():
        # Every such site must reveal a new offset in isolation. Under a
        # uniform local prior log2(size) is the entropy of its answer.
        site = int(np.argmax(np.where(suspect, size, 0)))
        random_site = int(rng.choice(np.flatnonzero(occupied & (size > 1))))
        # Free comparison. Valid as a deduction only under the stronger
        # assumption that all these origins share one missing direction.
        common = np.flatnonzero(possible[:, suspect].all(1))
        if len(common) == 1:
            pooled = WINDOW[common[0]]
    return passive, pooled, dict(choices=int(suspect.sum()), site=site,
                                 width=0 if site is None else int(size[site]),
                                 random_site=random_site)


def ask(site, observe):
    """Only one grain, no blockers. Read its displacement across either seam."""
    if site is None:
        return None
    before = np.zeros((N, N), 'u1')
    before.flat[site] = 1
    after = observe(before)
    dest = np.flatnonzero(after == 1)
    if len(dest) != 1:
        raise ValueError('An isolated probe must preserve its grain')
    y, x = divmod(site, N)
    v, u = divmod(int(dest[0]), N)
    offset = ((v-y+N//2) % N-N//2, (u-x+N//2) % N-N//2)
    if offset not in WINDOW:
        raise ValueError('Probe response outside the displacement window')
    return offset


def four_boards(offsets):
    """Equal target cost and coverage even when methods know different sets."""
    if len(offsets) < 2:
        return buckets.panels((4, N, 1, 0))
    x = buckets.panels(buckets.plan(offsets))
    if len(x) == 4:
        return x
    # A subset of a separated color is still separated. Split the first
    # color in two, without repeating or dropping any origin.
    a = x[0].copy()
    a[N//2:] = 0
    return np.stack([a, x[0]-a, x[1], x[2]])


def decode(graph, bit, offsets, x, y):
    """111's nearest signature, retaining its unique exact match mask."""
    offsets = tuple(offsets)
    hypotheses = offsets or WINDOW[:1]
    actual = design._signature(x, y, hypotheses)
    costs = []
    for direction in hypotheses:
        idx = design.indices([direction], np.zeros((N, N), 'u1'))
        pred = design.predict(graph, x, idx, bit)
        costs.append((design._signature(x, pred, hypotheses) != actual).sum(0))
    costs = np.stack(costs)
    accepted = ((costs == 0).sum(0) == 1) & bool(offsets)
    return design.indices(hypotheses, costs.argmin(0)), accepted.ravel()
