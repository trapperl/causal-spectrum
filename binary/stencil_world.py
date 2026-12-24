"""112. Hidden displacement triples, observation generator and forecast scorer."""
from hashlib import sha256

import numpy as np


N, STEPS = 48, 32
OFFSETS = tuple((dy, dx) for dy in range(-6, 7) for dx in range(-6, 7) if dy or dx)
AXES = (-2, -1)


def draw(seed):
    """Draw a separate ordered triple for each command, indexed by material."""
    rng = np.random.default_rng([seed, 112001])
    return tuple(tuple(OFFSETS[i] for i in rng.choice(len(OFFSETS), 3, replace=False))
                 for _ in range(2))


def _advance(x, layout, offsets):
    # Keep each proposal at its destination. Occupancy is read before any move.
    arrivals = [np.roll((x == 1) & (layout == k), delta, axis=AXES) & (x == 0)
                for k, delta in enumerate(offsets)]
    incoming = np.sum(arrivals, axis=0, dtype='u1')
    unique = incoming == 1
    after = x.copy()
    for proposed, (dy, dx) in zip(arrivals, offsets, strict=True):
        after[np.roll(proposed & unique, (-dy, -dx), axis=AXES)] = 0
    after[unique] = 1
    if not np.array_equal((x == 1).sum(AXES), (after == 1).sum(AXES)):
        raise ValueError('Grain count changed')
    return after, incoming, arrivals


def step(x, layout, offsets):
    """Return one synchronous update on a board or batch of boards."""
    return _advance(x, layout, offsets)[0]


def score(layout, stencils, start, cmds, paths):
    """Compare locked complementary forecasts against the hidden dynamics."""
    shape = (len(cmds)+1, 2, N, N)
    if not len(paths) or any(p.shape != shape or p.flags.writeable or p.dtype != np.uint8
                            or not (p[0] == start).all() for p in paths):
        raise ValueError('Expected locked forecast pairs from a shared start')
    pred = np.ascontiguousarray(np.stack(paths))
    truth = np.empty(shape, 'u1')
    truth[0] = start
    counts = np.zeros((len(paths), 5, 2), np.int64)
    activity = 0
    edge = np.logical_or.reduce([layout != np.roll(layout, (y, x), axis=AXES)
                                 for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x])
    for t, bit in enumerate(cmds):
        for j, action in enumerate((int(bit), 1-int(bit))):
            offsets = stencils[action]
            before = truth[t, j]
            after, incoming, arrivals = _advance(before, layout, offsets)
            truth[t+1, j] = after
            active = before != after
            activity += int(active.sum())
            a, b = pred[:, t, j], pred[:, t+1, j]
            exact = (a == before) & (b == after)
            hit, union = active & exact, active | (a != b)
            crossing = np.zeros_like(active)
            complete = exact.copy()
            for k, (proposal, delta) in enumerate(zip(arrivals, offsets, strict=True)):
                # Credit an event only if every source and the destination
                # agree with the reference at both ends of the transition.
                complete &= ~proposal | np.roll(exact, delta, axis=AXES)
                crossing |= proposal & (incoming == 1) & (layout != k)
            collision = incoming >= 2
            for m, (right, total) in enumerate(((hit & ~edge, union & ~edge),
                                                (hit & edge, union & edge),
                                                (complete & crossing, crossing),
                                                (complete & collision, collision))):
                counts[:, m, 0] += right.sum(AXES)
                counts[:, m, 1] += total.sum(AXES)
            if t == len(cmds)-1:
                counts[:, 4, 0] += hit.sum(AXES)
                counts[:, 4, 1] += union.sum(AXES)
    errors = (pred != truth).sum((1, 3, 4))
    return dict(counts=counts.tolist(), activity=activity, errors=errors.tolist(),
                truth=sha256(truth).hexdigest(), forecast=sha256(pred).hexdigest())
