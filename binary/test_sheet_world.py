"""Cross-check calculator semantics, hidden program generation and row exposure."""
from itertools import product
import unittest

import numpy as np

from sheet_world import BUTTONS, ROWS, TASKS, Sheet, execute, make, read


class SheetWorldTests(unittest.TestCase):
    def test_edits_recalculate_and_reject_cycles(self):
        s = Sheet(range(6))
        s.formula(5, 5, 3, 4)   # abs(D-E)
        s.formula(3, 2, 0, 1)   # capped A+B
        self.assertEqual(s.cells, (0, 0, 0, 0, None, None))
        s.formula(4, 3, 2, 1)   # floored C-B
        s.edit(0, 2)
        s.edit(1, 2)
        s.edit(2, 3)
        self.assertEqual(s.cells, (2, 2, 3, 3, 1, 2))
        s.edit(1, 0)
        self.assertEqual(s.cells, (2, 0, 3, 2, 3, 1))
        s.formula(4, 4, 0, 1)
        self.assertEqual(s.cells, (2, 0, 3, 2, 0, 2))
        before = s.cells
        for args in [(3, 0, 0, 3), (4, 0, 3, 1), (5, 0, 5, 0),
                     (5, 6, 0, 1), (1, 0, 1, 2), (5, 0, -1, 2)]:
            with self.assertRaises(ValueError):
                s.formula(*args)
        for args in [(0, 4), (-1, 1), (3, 1)]:
            with self.assertRaises(ValueError):
                s.edit(*args)
        self.assertEqual(s.cells, before)

    def test_all_buttons_and_wirings(self):
        probes = np.array(list(product(range(6), range(4), range(4))), np.uint8)
        wiring = np.array([np.arange(6), np.arange(6)[::-1]])
        inputs = np.broadcast_to(probes.T[:, None, :], (3, 2, 96))
        actual = read(wiring, *inputs)
        self.assertEqual(actual.dtype, np.uint8)
        for i in range(len(wiring)):
            s = Sheet(wiring[i])
            for j, (button, a, b) in enumerate(probes):
                s.edit(0, a)
                s.edit(1, b)
                s.formula(3, button, 0, 1)
                self.assertEqual(s.cells[3], actual[i, j])
        # A separate request per workbook returns only the selected bit pair.
        selected = read(wiring, *inputs[:, :, 72])
        self.assertEqual(selected.shape, (2,))
        np.testing.assert_array_equal(selected, actual[:, 72])
        # Changing the hidden mapping of unrequested buttons leaves replies intact.
        changed = wiring.copy()
        changed[:, [0, 1]] = changed[:, [1, 0]]
        np.testing.assert_array_equal(selected, read(changed, *inputs[:, :, 72]))
        np.testing.assert_array_equal(read(wiring, [3, 2], [0, 3], [[0, 2], [1, 2]]),
                                      [[0, 0], [2, 1]])

    def test_programs_and_hidden_targets(self):
        self.assertEqual((BUTTONS, TASKS), (6, 8))
        np.testing.assert_array_equal(ROWS, list(product(range(4), repeat=3)))
        w = make(749800, 16)
        y, p, wiring = w['targets'], w['programs'], w['wiring']
        self.assertEqual(y.dtype, np.uint8)
        self.assertEqual(y.shape, (16, 8, 64))
        self.assertEqual(p.shape, (16, 8, 3, 3))
        self.assertEqual(w['demos'].shape, (16, 8, 16))
        for i in range(len(wiring)):
            self.assertEqual(sorted(wiring[i]), list(range(6)))
            self.assertEqual(len(np.unique(y[i], axis=0)), TASKS)
            for j, program in enumerate(p[i]):
                self.assertEqual(len(set(program[:, 0])), 3)
                self.assertEqual(tuple(program[2, 1:]), (3, 4))
                self.assertEqual(set(program[:2, 1:].ravel()), {0, 1, 2})
                # An edit to each input cell can change the answer somewhere.
                for axis in range(3):
                    self.assertTrue(np.diff(y[i, j].reshape(4, 4, 4), axis=axis).any())
                demo = set(w['demos'][i, j])
                self.assertEqual(len(demo), 16)
                self.assertEqual(len(set(range(64))-demo), 48)
                s = Sheet(wiring[i])
                for k, formula in enumerate(program):
                    s.formula(k+3, *formula)
                for r, row in enumerate(ROWS):
                    for c, value in enumerate(row):
                        s.edit(c, value)
                    self.assertEqual(s.cells[5], y[i, j, r])
        # Audit programs can also use only raw inputs in their final cells.
        wiring = np.tile(np.arange(6), (2, 1))
        direct = p[:2, 0].copy()
        direct[:, 2] = [[0, 0, 1], [1, 2, 0]]
        np.testing.assert_array_equal(execute(wiring, direct),
                                      [np.minimum(ROWS[:, 0], ROWS[:, 1]),
                                       np.maximum(ROWS[:, 2], ROWS[:, 0])])

    def test_reproducible_but_independent_arrays_and_bad_calls(self):
        a, b, c = (make(seed, 5) for seed in (67, 67, 68))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
            self.assertFalse(np.shares_memory(a[key], b[key]))
            self.assertFalse(np.array_equal(a[key], c[key]))
        with self.assertRaises(ValueError):
            make(1, 0)
        for args in [([1], [0], [0]), ([-1]*5, [0]*5, [0]*5),
                     ([2]*5, [-1]*5, [0]*5), ([2]*5, [0]*5, [4]*5)]:
            with self.assertRaises(ValueError):
                read(a['wiring'], *args)
        p = a['programs'][:, 0].copy()
        p[0, 2, 1] = 5
        with self.assertRaises(ValueError):
            execute(a['wiring'], p)


if __name__ == '__main__':
    unittest.main()
