"""135. Matched sparse exceptions and regional changes on the 129 torus."""
import numpy as np

import world129 as world


BATCH, PROXIES, SIDE = 32, 32, 6
PILOT = ('pilot', 'stress', 'spot', 'dust', 'block')
FINAL = ('familiar', 'transfer', 'single', 'scattered', 'patch')
ROOTS = dict(zip(PILOT+FINAL, (16500135, 16500136, 16500137, 16500138, 16500138,
                              23500000, 23500001, 23500002, 23500003, 23500003), strict=True))
BATCHES = {**dict.fromkeys(PILOT, 4), **dict.fromkeys(FINAL, 128)}


def _patch(origins):
    """One 6 by 6 square per world, including squares across either seam."""
    y, x = np.indices((world.N, world.N))
    top, left = origins.T[:, :, None, None]
    return ((y-top) % world.N < SIDE) & ((x-left) % world.N < SIDE)


def inputs(split, index, batch=BATCH):
    """Return the episode, independent proxy paths and a scorer-only exception mask.

    Scattered and patch share streams 0 through 3. Only the exception locations
    differ, sampled with streams 4 and 5 respectively. Paired worlds may yield
    different replies to identical calibration boards.
    """
    if split not in ROOTS or not 0 <= index < BATCHES[split] or batch < 1:
        raise ValueError('Invalid study stream or batch')
    a, b, c, d, f, g = (np.random.default_rng([ROOTS[split], index, j]) for j in range(6))
    kind = FINAL[PILOT.index(split)] if split in PILOT else split
    mask = None
    if kind in ('familiar', 'transfer'):
        labels = world._hidden(a, batch, kind == 'transfer')
    else:
        base = world._smooth(a, batch)
        flip = a.integers(2, size=(batch, 1, 1)).astype(bool)
        if kind == 'patch':
            mask = _patch(g.integers(world.N, size=(batch, 2)))
        else:
            count = 1 if kind == 'single' else SIDE**2
            mask = np.zeros((batch, world.N**2), bool)
            if kind == 'single':
                sites = f.integers(world.N**2, size=(batch, 1))
            else:
                ids = np.broadcast_to(np.arange(world.N**2), mask.shape)
                sites = f.permuted(ids, axis=1)[:, :count]
            np.put_along_axis(mask, sites, True, axis=1)
            mask = mask.reshape(batch, world.N, world.N)
        labels = np.stack((base, base ^ flip ^ mask), axis=-1)
    episode = world.Episode(labels, *world._boards(b, batch), *world._forecasts(c, (batch,)))
    return episode, world._forecasts(d, (batch, PROXIES)), mask
