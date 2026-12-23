"""Behavior classes of calibrated spreadsheet programs for experiment 006.

Equal outputs on all 64 rows define a class. Only one recipe per class is
retained. Each tier is sorted by the 64-byte output, independent of layout.
"""
from functools import lru_cache
from itertools import product
from operator import index

import numpy as np

from sheet_world import BUTTONS, ROWS, read


_LEAVES = tuple(product(range(BUTTONS), range(3), range(3)))
# G takes F and one raw input, in either order.
_ENDINGS = tuple((button, a, b) for button in range(BUTTONS) for raw in range(3)
                 for a, b in ((5, raw), (raw, 5)))


def _first(outputs):
    """Index of the first recipe per behavior in bytewise sorted order."""
    packed = np.ascontiguousarray(outputs).view(np.dtype((np.void, len(ROWS))))
    return np.unique(packed.ravel(), return_index=True)[1]


def _enumerate(wiring):
    w = np.asarray(wiring)
    if (w.shape not in ((BUTTONS,), (1, BUTTONS)) or w.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(w.ravel()), np.arange(BUTTONS))):
        raise ValueError('Expected one layout with all six buttons')
    # Pay once for all 96 button and operand contexts. Enumeration below
    # uses only their observed responses, without consulting any task.
    keys = np.arange(BUTTONS*16)[None, :]
    t = read(w.reshape(1, BUTTONS), keys//16, keys//4 % 4, keys % 4).reshape(BUTTONS, 4, 4)
    op, left, right = np.array(_LEAVES).T
    raw = ROWS.T
    leaf = t[op[:, None], raw[left], raw[right]]
    # Flatten in D, E, F order as in experiment 005.
    basic = t[np.arange(BUTTONS)[None, None, :, None],
              leaf[:, None, None, :], leaf[None, :, None, :]].reshape(-1, len(ROWS))
    old_id = _first(basic)
    old = basic[old_id]

    # Extending a representative suffices because every ending depends on
    # the earlier result and one raw input, never on how F was computed.
    n = len(old)
    all_rows = np.empty((n + len(_ENDINGS)*n, len(ROWS)), dtype=np.uint8)
    all_rows[:n] = old
    for j, (button, a, b) in enumerate(_ENDINGS):
        x = old if a == 5 else raw[a]
        y = old if b == 5 else raw[b]
        all_rows[(j+1)*n:(j+2)*n] = t[button, x, y]
    # The old tier comes first, so ties across tiers retain the old recipe.
    unique = _first(all_rows)
    added = unique[unique >= n]
    output = np.vstack((old, all_rows[added]))
    frozen = np.frombuffer(output.tobytes(), dtype=np.uint8).reshape(output.shape)
    return frozen, n, old_id, added-n


def build(wiring):
    """Return the behavior table and original tier size for a given layout."""
    return _enumerate(wiring)[:2]


@lru_cache(maxsize=1)
def _canonical():
    return _enumerate(np.arange(BUTTONS))


def library():
    """Return a cached, read-only [classes, 64] table and original tier size."""
    return _canonical()[:2]


def witness(i):
    """Give an executable recipe for class i with canonical button layout.

    Each zero-based (button, left, right) triple creates the next cell
    after A, B and C. A three-instruction program ends in F, a four-
    instruction program in G.
    """
    table, n, old_id, added_id = _canonical()
    i = index(i)
    if not 0 <= i < len(table):
        raise IndexError('Behavior index outside the bank')
    ending = []
    if i >= n:
        op, i = divmod(int(added_id[i-n]), n)
        ending.append(_ENDINGS[op])
    pair, final = divmod(int(old_id[i]), BUTTONS)
    d, e = divmod(pair, len(_LEAVES))
    return [_LEAVES[d], _LEAVES[e], (final, 3, 4)] + ending
