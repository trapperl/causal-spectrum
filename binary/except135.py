"""135. Keep a default relation, or interpolate it when exceptions cluster."""
from functools import lru_cache

import numpy as np

import geometry135
import table130 as model


ARMS = ('original', 'count', 'neighborhood', 'spatial', 'nearest', 'fallback')
MIN_PAIRS, DENOM = 16, 8


@lru_cache(maxsize=1)
def distances():
    """Squared distances on a 24 by 24 torus. The maximum is 288."""
    xy = np.indices((24, 24), dtype=np.int16).reshape(2, -1)
    d = np.abs(xy[:, :, None]-xy[:, None, :])
    d2 = (np.minimum(d, 24-d)**2).sum(0, dtype=np.int16)
    d2.setflags(write=False)
    return d2


def local_vote(paired, minority):
    """A majority among the three nearest witnesses, including all boundary ties."""
    out = np.zeros_like(paired)
    for i in range(len(paired)):
        indices = np.flatnonzero(paired[i])
        if len(indices) < 3:
            raise ValueError('Three witnesses required')
        d = distances()[indices]
        threshold = np.partition(d, 2, axis=0)[2]
        near = d <= threshold
        exception = minority[i].ravel()[indices]
        out[i].flat[:] = 2*near[exception].sum(0) > near.sum(0)
    return out


def evidence(known, positive):
    """Public sites measured in both directions vote for a default relationship."""
    k, x = model.fields(known, positive)
    paired, flip = k[..., 2], x[..., 2]
    pairs = paired.sum((1, 2))
    majority = 2*flip.sum((1, 2)) > pairs
    minority = paired & (flip ^ majority[:, None, None])
    count = minority.sum((1, 2))
    eligible = (pairs >= MIN_PAIRS) & (count > 0) & (DENOM*count <= pairs)
    return paired, minority, dict(pairs=pairs, minority=count, majority=majority, eligible=eligible)


def _complete(known, positive, raw, paired, direction, rate):
    """Only the unmeasured XOR evidence changes. Keep all measured signs."""
    z = raw.copy()
    d = np.where(direction, model.Q-rate[:, None, None], rate[:, None, None])
    z[..., 2] = np.where(paired, raw[..., 2], d)
    return np.where(known, positive, model.couple(z) >= model.Q//2)


def vicinity(minority):
    """Cells within three steps in either coordinate of a minority witness."""
    near = minority
    for axis in (1, 2):
        near = np.logical_or.reduce([np.roll(near, d, axis) for d in range(-3, 4)])
    return near


def complete(known, positive, table, vote=local_vote, geometry=geometry135.statistics, region=vicinity):
    """Six completions of the very same observations. No truth or stream input."""
    if known.ndim != 4 or not len(known):
        raise ValueError('Expected a nonempty batch')
    paired, minority, info = evidence(known, positive)
    info.update(geometry(paired, minority))
    old = model.infer(known, positive, table)[0] >= model.Q//2
    count, nearest = old.copy(), old.copy()
    keep = info['eligible']
    if keep.any():
        k, x, w = known[keep], positive[keep], paired[keep]
        raw = model.lookup(k, x, table)
        rate = model.rounded(model.Q*info['minority'][keep], info['pairs'][keep]).clip(1, model.Q-1)
        default = info['majority'][keep, None, None]
        count[keep] = _complete(k, x, raw, w, default, rate)
        nearest[keep] = _complete(k, x, raw, w, default ^ vote(w, minority[keep]), rate)
    near = region(minority)
    info['near_sites'] = near.sum((1, 2))
    neighborhood = np.where(near[..., None], old, count)
    clustered = info['clustered'][:, None, None, None]
    spatial = np.where(clustered, neighborhood, count)
    fallback = np.where(clustered, old, count)
    maps = np.stack((old, count, neighborhood, spatial, nearest, fallback), 1)
    if not np.array_equal(maps & known[:, None], np.broadcast_to(positive[:, None], maps.shape)):
        raise ValueError('A measured direction changed')
    return maps, info
