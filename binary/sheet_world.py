"""Three editable inputs and three persistent formulas for experiment 005.

Cells A..F are numbered 0..5. The two intermediate formulas D and E
reference A..C. The final formula F can reference A..E. Only observed
results of edits and selected examples should reach the learner.
"""
from itertools import product
from operator import index

import numpy as np


ROWS = np.array(list(product(range(4), repeat=3)), dtype=np.uint8)
BUTTONS = 6
TASKS = 8
_REFS = np.array([refs for refs in product(range(3), repeat=4)
                  if refs[0] != refs[1] and refs[2] != refs[3]
                  and len(set(refs)) == 3], dtype=np.int64)


def _cell(value, stop):
    i = index(value)
    if not 0 <= i < stop:
        raise ValueError('Cell, button or value out of range')
    return i


class Sheet:
    """An interactive sheet. Empty formulas, including their dependents, are blank."""

    def __init__(self, wiring):
        self._wiring = tuple(map(index, wiring))
        if sorted(self._wiring) != list(range(BUTTONS)):
            raise ValueError('Expected a permutation of the six buttons')
        self._inputs = [0, 0, 0]
        self._formulas = [None, None, None]

    def edit(self, cell, value):
        self._inputs[_cell(cell, 3)] = _cell(value, 4)

    def formula(self, cell, button, left, right):
        if not 3 <= index(cell) <= 5:
            raise ValueError('Expected formula cell D, E or F')
        stop = 5 if cell == 5 else 3
        self._formulas[cell-3] = (_cell(button, BUTTONS), _cell(left, stop),
                                  _cell(right, stop))

    @property
    def cells(self):
        values = self._inputs.copy()
        for formula in self._formulas:
            result = None
            if formula is not None:
                button, i, j = formula
                a, b = values[i], values[j]
                if a is not None and b is not None:
                    result = (min(a, b), max(a, b), min(3, a+b), max(0, a-b),
                              min(3, a*b), abs(a-b))[self._wiring[button]]
            values.append(result)
        return tuple(values)


def _bounded(values, stop):
    a = np.asarray(values)
    if a.dtype.kind not in 'iu' or not a.size or a.min() < 0 or a.max() >= stop:
        raise ValueError('Invalid spreadsheet values')
    return a


def read(wiring, buttons, left, right):
    """Apply one anonymous formula per entry, preserving the leading book axis."""
    wiring = _bounded(wiring, BUTTONS)
    if wiring.ndim != 2 or wiring.shape[1] != BUTTONS:
        raise ValueError('Expected a wiring matrix with six columns')
    args = [_bounded(x, stop) for x, stop in ((buttons, BUTTONS), (left, 4), (right, 4))]
    if any(x.ndim == 0 or len(x) != len(wiring) for x in args):
        raise ValueError('Expected a leading book axis on every input')
    dim = max(x.ndim for x in args)
    button, a, b = [x.reshape(x.shape+(1,)*(dim-x.ndim)) for x in args]
    code = np.take_along_axis(wiring, button.reshape(len(wiring), -1), 1).reshape(button.shape)
    # Signed arithmetic keeps a-b exact even when the observable cells are uint8.
    a, b = a.astype(np.int16, copy=False), b.astype(np.int16, copy=False)
    result = np.where(code == 0, np.minimum(a, b),
             np.where(code == 1, np.maximum(a, b),
             np.where(code == 2, np.minimum(3, a+b),
             np.where(code == 3, np.maximum(0, a-b),
             np.where(code == 4, np.minimum(3, a*b), np.abs(a-b))))))
    return result.astype(np.uint8)


def execute(wiring, programs):
    """Recalculate the output of one three-formula sheet per book on all 64 rows."""
    p = _bounded(programs, BUTTONS)
    if (p.shape != (len(wiring), 3, 3) or (p[:, :2, 1:] >= 3).any()
            or (p[:, 2, 1:] >= 5).any()):
        raise ValueError('Malformed or circular formula reference')
    cells = np.empty((len(p), 5, len(ROWS)), dtype=np.uint8)
    cells[:, :3] = ROWS.T
    books = np.arange(len(p))
    for i in range(3):
        button, left, right = p[:, i].T
        result = read(wiring, button, cells[books, left], cells[books, right])
        if i < 2:
            cells[:, i+3] = result
    return result


def _permutations(rng, count, width):
    return rng.permuted(np.broadcast_to(np.arange(width), (count, width)), axis=1)


def make(base, books):
    """Construct private changing goals and independent public demo row indices.

    Distinctness and input dependence are checked on the complete grid.
    Shuffle after rejection sampling to avoid easier goals appearing earlier.
    """
    books = index(books)
    if books < 1:
        raise ValueError('Expected at least one workbook')

    def rng(part):
        return np.random.default_rng([89100, index(base), part])

    wiring = _permutations(rng(0), books, BUTTONS)
    actions, refs = rng(1), rng(2)
    targets = np.empty((books, TASKS, len(ROWS)), dtype=np.uint8)
    programs = np.empty((books, TASKS, 3, 3), dtype=np.int64)
    for t in range(TASKS):
        pending = np.arange(books)
        for _ in range(128):
            n = len(pending)
            p = np.empty((n, 3, 3), dtype=np.int64)
            p[:, :, 0] = _permutations(actions, n, BUTTONS)[:, :3]
            p[:, :2, 1:] = refs.choice(_REFS, n).reshape(n, 2, 2)
            p[:, 2, 1:] = (3, 4)
            y = execute(wiring[pending], p)
            grid = y.reshape(n, 4, 4, 4)
            good = np.ones(n, dtype=bool)
            for axis in (1, 2, 3):
                first = np.take(grid, [0], axis=axis)
                good &= (grid != first).any(axis=(1, 2, 3))
            good &= (targets[pending, :t] != y[:, None]).any(axis=2).all(axis=1)
            accepted = pending[good]
            targets[accepted, t] = y[good]
            programs[accepted, t] = p[good]
            pending = pending[~good]
            if not len(pending):
                break
        else:
            raise RuntimeError('Could not generate distinct spreadsheet targets')

    order = _permutations(rng(3), books, TASKS)
    ids = np.arange(books)[:, None]
    demos = _permutations(rng(4), books*TASKS, len(ROWS))[:, :16]
    return dict(wiring=wiring, targets=targets[ids, order], programs=programs[ids, order],
                demos=demos.reshape(books, TASKS, 16))
