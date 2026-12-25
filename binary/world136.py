"""136. Fresh worlds for learning to select a completion from public evidence."""
import numpy as np

import world129 as world


BATCH, PROXIES = 32, 32
TRAIN = 'train'
PILOT = ('practice', 'stress')
FINAL = ('scattered', 'novel', 'single', 'patch', 'familiar', 'transfer')
_STREAMS = (TRAIN,)+PILOT+FINAL
ROOTS = dict(zip(_STREAMS, (18600136, 16600136, 16600137, *range(23600000, 23600006)), strict=True))
BATCHES = dict(zip(_STREAMS, (256, 4, 4, 128, 128, 64, 64, 32, 32), strict=True))
KINDS = ('scattered', 'square', 'multiple', 'band', 'four', 'irregular',
         'single', 'patch', 'familiar', 'transfer')
N = world.N
_Y, _X = np.indices((N, N))


def _one(rng, available):
    """Choose one uniform site per mask, weighted by sites rather than incident edges."""
    flat = available.reshape(len(available), N*N)
    rank = rng.integers(flat.sum(1))
    selected = (flat.cumsum(1) > rank[:, None]).argmax(1)
    return np.divmod(selected, N)


def _rectangles(top, left, height, width):
    dy = (_Y-top[:, None, None]) % N
    dx = (_X-left[:, None, None]) % N
    return (dy < height[:, None, None]) & (dx < width[:, None, None])


def _squares(rng, counts, side, gap):
    """Uniform feasible origin at each step. Each placement rules out at most
    (2*(side+gap)-1)**2 origins. Even the final square has available positions.
    """
    out = np.zeros((len(counts), N, N), bool)
    available = np.ones_like(out)
    radius = side+gap-1
    for i in range(int(counts.max())):
        rows = counts > i
        top, left = _one(rng, available[rows])
        size = np.full(len(top), side)
        out[rows] |= _rectangles(top, left, size, size)
        blocked = np.full(len(top), 2*radius+1)
        available[rows] &= ~_rectangles(top-radius, left-radius, blocked, blocked)
    return out


def _grow(rng, batch):
    """Add one uniformly chosen unoccupied four-neighbor of the region at a time."""
    out = np.zeros((batch, N, N), bool)
    rows = np.arange(batch)
    out[rows, rng.integers(N, size=batch), rng.integers(N, size=batch)] = True
    for _ in range(35):
        border = np.roll(out, 1, 1) | np.roll(out, -1, 1) | np.roll(out, 1, 2) | np.roll(out, -1, 2)
        y, x = _one(rng, border & ~out)
        out[rows, y, x] = True
    return out


def _mask(kind, rng, batch, mixed):
    if kind in ('scattered', 'single'):
        counts = (rng.choice([1, 9, 16, 25, 36, 49, 64], size=batch) if mixed
                  else np.full(batch, 1 if kind == 'single' else 36))
        # Ranks sampled without replacement give an exact uniform subset.
        ranks = rng.permuted(np.broadcast_to(np.arange(N*N), (batch, N*N)), axis=1)
        return (ranks < counts[:, None]).reshape(batch, N, N)
    if kind in ('square', 'patch', 'band'):
        top, left = rng.integers(N, size=(2, batch))
        if kind == 'band':
            height = rng.choice([2, 18], size=batch)
            width = 36//height
        else:
            height = width = rng.integers(2, 8, size=batch) if mixed else np.full(batch, 6)
        return _rectangles(top, left, height, width)
    if kind == 'multiple':
        return _squares(rng, rng.choice([2, 4, 6, 9, 12], size=batch), 2, 0)
    if kind == 'four':
        return _squares(rng, np.full(batch, 4), 3, 1)
    if kind == 'irregular':
        return _grow(rng, batch)
    raise ValueError('Unknown exception family')


def inputs(split, index, batch=BATCH):
    """Return (episode, proxy draws, scorer-only family codes).

    Streams 0..3 keep the independent roles used by 135. Stream 4 selects
    families, stream 5 draws the exception counts and positions.
    """
    if (split not in ROOTS or not isinstance(index, (int, np.integer))
            or not isinstance(batch, (int, np.integer))
            or not 0 <= index < BATCHES[split] or batch < 1):
        raise ValueError('Invalid study stream or batch')
    a, b, c, d, f, g = (np.random.default_rng([ROOTS[split], index, j]) for j in range(6))
    mixed = split in (TRAIN, 'practice')
    if mixed:
        codes = np.maximum(f.integers(4, size=batch)-1, 0)
    elif split in ('stress', 'novel'):
        codes = f.integers(3, 6, size=batch)
    else:
        codes = np.full(batch, KINDS.index(split), np.int64)
    if split in ('familiar', 'transfer'):
        labels = world._hidden(a, batch, split == 'transfer')
    else:
        base = world._smooth(a, batch)
        flip = a.integers(2, size=(batch, 1, 1)).astype(bool)
        mask = np.empty_like(base)
        for code in np.unique(codes):
            rows = codes == code
            mask[rows] = _mask(KINDS[code], g, int(rows.sum()), mixed)
        labels = np.stack((base, base ^ flip ^ mask), axis=-1)
    e = world.Episode(labels, *world._boards(b, batch), *world._forecasts(c, (batch,)))
    return e, world._forecasts(d, (batch, PROXIES)), codes
