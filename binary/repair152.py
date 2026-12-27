"""Learn two count-based repair rules from the same damaged sketches.

Each row of a count table is (observations, clean ink targets). The low
nine pattern bits hold the observed center and eight neighbors. Four more
bits extend the pattern. All inputs to a pass come from one frozen page.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np


RULES = ("surrounding", "earlier")
OFFSETS = {
    "surrounding": ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
                    (-2, 0), (0, 2), (2, 0), (0, -2)),
    # The first eight match picture_memory.NEAR, without requiring PyTorch here.
    "earlier": ((0, -1), (-1, 0), (-1, -1), (-1, 1), (0, -2), (-2, 0), (-1, 2), (-1, -2),
                (-2, -2), (-2, -1), (-2, 1), (-2, 2)),
}
NARROW, WIDE = 1 << 9, 1 << 13
BATCH = 1024
_axis = np.arange(28, dtype=np.int32)//4
TILE = 7*_axis[:, None] + _axis[None, :]


def _binary(pages):
    if (pages.dtype != np.uint8 or pages.shape[-2:] != (28, 28)
            or not pages.size or pages.max() > 1):
        raise ValueError("expected nonempty binary uint8 sketches of size 28 by 28")


def _validate(pages, styles, nstyles):
    _binary(pages)
    if (pages.ndim != 4 or pages.shape[0] != 10 or styles.shape != pages.shape[:2]
            or styles.dtype.kind not in "iu" or not 1 <= nstyles <= 100
            or styles.min() < 0 or styles.max() >= nstyles):
        raise ValueError("expected ten animals and valid per-animal styles")


def damage(clean, seed):
    """Flip dots first, then erase a square centered on original ink.

    PCG64 draws one uniform per pixel in sketch order, then all radii,
    then the ranks of the square centers among row-major original ink dots.
    Empty drawings still receive pixel noise but no square.
    """
    _binary(clean)
    if clean.ndim != 3:
        raise ValueError("expected one animal")
    rng = np.random.Generator(np.random.PCG64(seed))
    dirty = np.empty(clean.shape, np.uint8)
    rates = np.array([.01, .20], dtype=np.float64)
    for i in range(0, len(clean), BATCH):
        part = clean[i:i+BATCH]
        dirty[i:i+BATCH] = part ^ (rng.random(part.shape) < rates[part])
    radius = rng.integers(1, 3, size=len(clean))
    counts = clean.sum(axis=(1, 2), dtype=np.int64)
    ranks = rng.integers(np.maximum(1, counts))
    for i in range(0, len(clean), BATCH):
        part = counts[i:i+BATCH]
        ids = np.flatnonzero(part)
        which = np.cumsum(part)-part + ranks[i:i+BATCH]
        at = np.flatnonzero(clean[i:i+BATCH])[which[ids]] % 784
        y, x = np.divmod(at, 28)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                inside = ((radius[i+ids] >= max(abs(dx), abs(dy))) &
                          (y+dy >= 0) & (y+dy < 28) & (x+dx >= 0) & (x+dx < 28))
                dirty[i+ids[inside], y[inside]+dy, x[inside]+dx] = 0
    return dirty


def _codes(pages, rule):
    """Zero outside the page. Bit zero is the damaged or current center."""
    code = pages.astype(np.uint16)
    pad = np.pad(code, ((0, 0), (2, 2), (2, 2)))
    for b, (dy, dx) in enumerate(OFFSETS[rule], start=1):
        code |= pad[:, 2+dy:30+dy, 2+dx:30+dx] << b
    return code


def _count(clean, dirty, styles, nstyles, rule):
    """Fit one animal. Marginalize the wide table to obtain its exact parent."""
    wide = np.zeros((nstyles, 49, WIDE, 2), np.int32)
    for style in np.unique(styles):
        rows = np.flatnonzero(styles == style)
        for start in range(0, len(rows), BATCH):
            ids = rows[start:start+BATCH]
            # Count targets 0 and 1 separately in adjacent slots, then
            # convert the first slot to the observation total below.
            bins = 2*(TILE*WIDE + _codes(dirty[ids], rule)) + clean[ids]
            freq = np.bincount(bins.ravel(), minlength=49*WIDE*2)
            wide[style] += freq.reshape(49, WIDE, 2).astype(np.int32)
    wide[..., 0] += wide[..., 1]
    narrow = wide.reshape(nstyles, 49, WIDE//NARROW, NARROW, 2).sum(axis=2, dtype=np.int32)
    return narrow, wide


def _digest(narrow, wide):
    h = sha256(narrow)
    h.update(wide)
    return h.hexdigest()


def fit(folder, ordered, styles, nstyles, damage_seed):
    """Write private counts once. The manifest is written last, after all animals."""
    _validate(ordered, styles, nstyles)
    if ordered.size > np.iinfo(np.int32).max:
        raise ValueError("too many observations for int32 counts")
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    counts = np.empty((2, 10, NARROW, 2), np.int32)
    digests = np.empty((2, 10), dtype="U64")
    for animal, clean in enumerate(ordered):
        dirty = damage(clean, damage_seed+animal)
        for r, rule in enumerate(RULES):
            narrow, wide = _count(clean, dirty, styles[animal], nstyles, rule)
            counts[r, animal] = narrow.sum(axis=(0, 1), dtype=np.int32)
            totals = counts[r, animal].sum(axis=0, dtype=np.int64)
            if tuple(totals) != (clean.size, clean.sum()):
                raise RuntimeError("repair count mismatch")
            digests[r, animal] = _digest(narrow, wide)
            np.save(folder/f"{rule}-{animal}-9.npy", narrow, allow_pickle=False)
            np.save(folder/f"{rule}-{animal}-13.npy", wide, allow_pickle=False)
            del narrow, wide
    np.savez(folder/"counts.npz", nstyles=nstyles, counts=counts, digests=digests)


def _load(folder, rule, animal, nstyles, digest):
    def read(bits):
        a = np.load(folder/f"{rule}-{animal}-{bits}.npy", mmap_mode="r", allow_pickle=False)
        if a.dtype != np.int32 or a.shape != (nstyles, 49, 1 << bits, 2):
            raise ValueError("invalid repair table")
        return a

    narrow, wide = read(9), read(13)
    if _digest(narrow, wide) != digest:
        raise ValueError("frozen repair table changed")
    return narrow, wide


def _refine(parent, counts):
    # Separate float64 operations, including at the two decision boundaries.
    weighted = parent * 8.0
    numerator = weighted + counts[..., 1]
    return numerator / (counts[..., 0] + 8.0)


def _predict(pages, styles, rule, pool, animal, narrow, wide):
    code = _codes(pages, rule)
    low = code & (NARROW-1)
    style = styles[:, None, None]
    prior = (pool[:, 1] + .5) / (pool[:, 0] + 1.0)
    animal_p = _refine(prior, animal)
    local = _refine(animal_p[low], narrow[style, TILE, low])
    return _refine(local, wide[style, TILE, code])


def _decide(pages, p):
    revised = pages.copy()
    revised[p >= 2.0/3.0] = 1
    revised[p <= 1.0/3.0] = 0
    return revised


def apply(folder, pages, styles):
    """Return uint8 pages indexed by rule, pass, animal, attempt, row and column."""
    folder = Path(folder)
    with np.load(folder/"counts.npz", allow_pickle=False) as saved:
        nstyles = int(saved["nstyles"])
        counts, digests = saved["counts"], saved["digests"]
    _validate(pages, styles, nstyles)
    pool = counts.sum(axis=1, dtype=np.int32)
    result = np.empty((2, 2, *pages.shape), dtype=np.uint8)
    for r, rule in enumerate(RULES):
        for animal, first in enumerate(pages):
            narrow, wide = _load(folder, rule, animal, nstyles, digests[r, animal])
            s = styles[animal]
            if np.any(narrow[..., 0].sum(axis=(1, 2))[s] == 0):
                raise ValueError("cannot revise with an empty style")
            current = first
            for step in range(2):
                p = _predict(current, s, rule, pool[r], counts[r, animal], narrow, wide)
                current = _decide(current, p)
                result[r, step, animal] = current
            del narrow, wide
    return result
