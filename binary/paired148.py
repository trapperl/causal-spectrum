"""Coupled, one-example refits of the local drawing rule from 146."""

import numpy as np

from binary import strokes146 as strokes


def _pair(train, past, uniforms):
    """Refit all five count tables and compare two histories on the same draws."""
    code = strokes.contexts(train).reshape(8, -1)
    # The local model uses none of the pooled priors returned by _fit.
    tables, _ = strokes._fit(train.reshape(code.shape), code,
                             np.zeros((2, strokes.CODES), dtype=np.int64))
    pad = np.zeros((len(uniforms), 31, 34), dtype=np.int64)
    forced = np.empty_like(uniforms, dtype=np.uint8)
    query = np.empty((2, len(uniforms)), dtype=np.int64)
    for y, x in np.ndindex(28, 28):
        query[0] = sum(pad[:, 3+y+dy, 3+x+dx] << bit
                       for bit, (dy, dx) in enumerate(strokes.NEAR))
        query[1] = past[:, y, x]
        p, n, k = strokes._local(tables, 28*y+x, query)
        # Only the free path feeds a changed dot into the next prediction.
        pad[:, 3+y, 3+x], forced[:, y, x] = uniforms[:, y, x] < strokes._finish(n, k, p)
    return pad[:, 3:, 3:-3].astype(np.uint8), forced


def _first(drawings, base):
    """First differing dot in reading order, with 784 for an unchanged drawing."""
    changed = (drawings != base).reshape(len(base), 784)
    return np.where(changed.any(axis=1), changed.argmax(axis=1), 784)


def generate(train, replacements, base, uniforms):
    """Return free and forced binary arrays indexed by slot, replacement, draw, y, x.

    The caller supplies eight training sketches, a same-animal replacement pool,
    original local draws, and the exact 146 thresholds that produced those draws.
    Each replacement changes one slot in the original eight, independently.
    """
    train, replacements, base, uniforms = map(np.asarray, (train, replacements, base, uniforms))
    for a in (train, replacements, base):
        if (a.ndim != 3 or a.shape[1:] != (28, 28) or not len(a)
                or a.dtype.kind not in "biu" or np.any((a < 0) | (a > 1))):
            raise ValueError("Expected nonempty stacks of binary 28 by 28 images")
    if len(train) != 8:
        raise ValueError("Expected eight training sketches")
    if (uniforms.shape != base.shape or uniforms.dtype != np.int64
            or np.any((uniforms < 0) | (uniforms >= strokes.SCALE))):
        raise ValueError("Expected one matching int64 threshold grid per drawing")

    past = strokes.contexts(base)
    for label, control in (("original", train), ("reversed", train[::-1])):
        for result in _pair(control, past, uniforms):
            if not np.array_equal(result, base):
                raise ValueError(f"{label} replay mismatch")

    free = np.empty((8, len(replacements), *base.shape), dtype=np.uint8)
    forced = np.empty_like(free)
    for slot, j in np.ndindex(8, len(replacements)):
        changed = train.copy()
        changed[slot] = replacements[j]
        a, b = _pair(changed, past, uniforms)
        if not np.array_equal(_first(a, base), _first(b, base)):
            raise ValueError("Free and forced histories disagree on the first changed dot")
        free[slot, j], forced[slot, j] = a, b
    return free, forced


def position(train, replacements, uniforms):
    """Draw from the zero-neighbor 146 table, with matched one-sketch swaps.

    Return the original (draw, y, x) and redraws (slot, replacement, draw, y, x).
    Each dot depends only on its own ink count and its original threshold.
    """
    train, replacements, uniforms = map(np.asarray, (train, replacements, uniforms))
    for a in (train, replacements):
        if (a.ndim != 3 or a.shape[1:] != (28, 28) or not len(a)
                or a.dtype.kind not in "biu" or np.any((a < 0) | (a > 1))):
            raise ValueError("Expected nonempty stacks of binary 28 by 28 images")
    if len(train) != 8:
        raise ValueError("Expected eight training sketches")
    if (uniforms.ndim != 3 or uniforms.shape[1:] != (28, 28) or not len(uniforms)
            or uniforms.dtype != np.int64 or np.any((uniforms < 0) | (uniforms >= strokes.SCALE))):
        raise ValueError("Expected nonempty int64 threshold grids in range")

    def draw(ink):
        p = strokes._update(8, ink, 1, strokes.SCALE//5)
        p = np.clip(p, strokes.SCALE//500, strokes.SCALE-strokes.SCALE//500)
        return (uniforms < p).astype(np.uint8)

    original = draw(train.sum(axis=0, dtype=np.int64))
    if not np.array_equal(original, draw(train[::-1].sum(axis=0, dtype=np.int64))):
        raise ValueError("Position-only reversed replay mismatch")
    redraws = np.empty((8, len(replacements), *original.shape), dtype=np.uint8)
    for slot in range(8):
        others = train[np.arange(8) != slot].sum(axis=0, dtype=np.int64)
        if not np.array_equal(original, draw(others + train[slot].astype(np.int64))):
            raise ValueError("Position-only self-swap mismatch")
        for j, replacement in enumerate(replacements):
            changed = draw(others + replacement.astype(np.int64))
            if np.any((changed != original) & (replacement == train[slot])):
                raise ValueError("Position-only change outside the swapped ink")
            redraws[slot, j] = changed
    return original, redraws
