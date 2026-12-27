"""Two time scales for 150. Refresh a sketch selection every four finished rows."""

import numpy as np

from binary import strokes146 as s


MODES = ("full", "fast", "random", "ink", "shuffled", "map")
POOL, KEEP, BAND = 128, 8, 4
BANDS = 28//BAND
# Fast alone uses every example at weight 1/16. Multiply smoothing weights
# by 16 instead of dividing the integer counts, preserving exact rounding.
SMOOTH = np.array([1, POOL//KEEP, 1, 1, 1, 1], np.int64)[:, None]


def cells(images, completed):
    """Ink counts in completed 4x4 tiles. Ignore the current and future rows."""
    if not 0 <= completed <= BANDS or images.shape[-2:] != (28, 28):
        raise ValueError("invalid page or completed band count")
    prefix = images[..., :completed*BAND, :]
    tiled = prefix.reshape(*images.shape[:-2], completed, BAND, BANDS, BAND)
    return tiled.sum(axis=(-3, -1), dtype=np.int64)


def tie_ranks(seed, count):
    """Independent ranks per drawing, shared by selectors across all updates."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(POOL) for _ in range(count)])


def choose(train, pages, completed, ranks):
    """Return three sets of eight indices per drawing, sorted by pool index."""
    if not 1 <= completed < BANDS:
        raise ValueError("no next selection at this boundary")
    target = cells(train, completed)
    current = cells(pages[3:], completed)
    # Ink-only sees one number per band. The two spatial paths see seven.
    band = np.abs(current[0].sum(-1)[:, None] - target.sum(-1)).sum(-1)
    spatial = np.abs(current[1:, :, None]-target).sum(axis=(-2, -1))
    distance = np.concatenate((band[None], spatial), axis=0)
    # Unique integer keys. A tie rank can never change a non-tied order.
    key = distance*POOL + ranks
    ids = np.argpartition(key, KEEP-1, axis=-1)[..., :KEEP].copy()
    ids[1] = (ids[1]+POOL//2) % POOL
    return np.sort(ids, axis=-1)


def probabilities(tables, codes, ink, place, query, selected):
    """Six predictions using the same five levels, trust and clipping as 146.

    Full and fast use all training examples. Remaining paths use eight each.
    For the first four rows the three selectors share fast's distribution.
    """
    count = query.shape[1]
    slots = np.broadcast_to(np.arange(KEEP), (1, count, KEEP))
    if selected is not None:
        slots = np.concatenate((slots, selected), axis=0)
    m = 2+len(slots)
    delta = query[2:m, :, None] ^ codes[slots, place]
    labels = ink[slots, place]
    p = s.SCALE//5
    n, k = np.empty((2, m, count), np.int64)
    for table, bits, trust in zip(tables, s.LEVELS, s.TRUST, strict=True):
        mask = (1 << bits)-1
        n[:2], k[:2] = table[:, (place << bits)+(query[:2] & mask)]
        match = (delta & mask) == 0
        n[2:] = match.sum(-1)
        k[2:] = (labels*match).sum(-1)
        p = s._update(n, k, SMOOTH[:m]*trust, p)
    if selected is None:
        p = p[[0, 1, 2, 1, 1, 1]]
    return np.clip(p, s.SCALE//500, s.SCALE-s.SCALE//500)


def draw(train, uniforms, ranks):
    """Use one threshold per dot across all methods. Keep individual maps local."""
    train, uniforms, ranks = map(np.asarray, (train, uniforms, ranks))
    if train.shape != (POOL, 28, 28):
        raise ValueError("expected 128 training sketches")
    if (uniforms.ndim != 3 or uniforms.shape[1:] != (28, 28) or not len(uniforms)
            or uniforms.dtype != np.int64 or np.any((uniforms < 0) | (uniforms >= s.SCALE))):
        raise ValueError("invalid threshold grids")
    if (ranks.shape != (len(uniforms), POOL) or ranks.dtype.kind not in "iu"
            or not np.all(np.sort(ranks, axis=1) == np.arange(POOL))):
        raise ValueError("invalid tie ranks")
    codes = s.contexts(train).reshape(POOL, 784)
    ink = train.reshape(POOL, 784)
    tables, _ = s._fit(ink, codes, np.zeros((2, s.CODES), np.int64))
    pad = np.zeros((len(MODES), len(uniforms), 31, 34), np.int64)
    pages = pad[:, :, 3:, 3:-3]
    history = np.empty((BANDS-1, 3, len(uniforms), KEEP), np.int64)
    slots = None
    for band in range(BANDS):
        if band:
            slots = choose(train, pages, band, ranks)
            history[band-1] = slots
        for y in range(BAND*band, BAND*(band+1)):
            for x in range(28):
                query = sum(pad[:, :, 3+y+dy, 3+x+dx] << bit
                            for bit, (dy, dx) in enumerate(s.NEAR))
                p = probabilities(tables, codes, ink, 28*y+x, query, slots)
                pages[:, :, y, x] = uniforms[:, y, x] < p
    if np.any(pages[3:, :, :BAND] != pages[1, :, :BAND]):
        raise RuntimeError("matched first band mismatch")
    if np.any(np.diff(history, axis=-1) <= 0):
        raise RuntimeError("repeated example in selection")
    return pages.astype(np.uint8), history


def activity(pages, history):
    """Selection changes from the third band on, plus differences from fast."""
    changes = pages != pages[1]
    records = {}
    for i, key in enumerate(MODES):
        records[key] = dict(changed_dots=int(changes[i].sum()),
                            changed_drawings=int(changes[i].any((-1, -2)).sum()))
        if i >= 3:
            ids = history[:, i-3]
            turnover = ~(ids[1:, :, :, None] == ids[:-1, :, None, :]).any(-1)
            records[key].update(boundaries=turnover.shape[0]*turnover.shape[1],
                                revisions=int(turnover.any(-1).sum()),
                                new_slots=int(turnover.sum()),
                                distinct_examples=sum(len(np.unique(v)) for v in ids.transpose(1, 0, 2)))
    return records
