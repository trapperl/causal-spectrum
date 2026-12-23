"""Tests for one-step controls, including ambiguous training sets."""
from itertools import permutations, product
import unittest

import numpy as np

from logic_controls import fit_controls


class ControlTests(unittest.TestCase):
    def test_literals_and_copy(self):
        x = np.array(list(product((0, 1), repeat=5)), dtype=np.uint8)
        y = np.column_stack((x[:, 4], x[:, 1] ^ 1, np.zeros(len(x), int), np.ones(len(x), int)))
        controls = fit_controls(x, y)
        np.testing.assert_array_equal(controls['literal'](x), y)
        np.testing.assert_array_equal(controls['copy'](x), x[:, :4])
        for predict in controls.values():
            self.assertEqual(predict(x).dtype, np.uint8)
            self.assertEqual(predict(x[:0]).shape, (0, 4))

    def test_global_assignment(self):
        rng = np.random.default_rng(118)
        x = rng.integers(2, size=(23, 7), dtype=np.uint8)
        y = rng.integers(2, size=(23, 5), dtype=np.uint8)
        best = min((int((x[:, p] != y).sum()), p) for p in permutations(range(5)))[1]
        q = np.eye(7, dtype=np.uint8)
        np.testing.assert_array_equal(fit_controls(x, y)['permutation'](q), q[:, best])

    def test_nearest_uses_all_columns_and_first_tie(self):
        x = np.array([[0, 1, 1], [1, 0, 0]], dtype=np.uint8)
        y = np.array([[0], [1]], dtype=np.uint8)
        near = fit_controls(x, y)['nearest']
        np.testing.assert_array_equal(near([[0, 0, 0]]), [[1]])
        tied = fit_controls(x[:, :2], y)['nearest']
        np.testing.assert_array_equal(tied([[1, 1]] * 257), [[0]] * 257)

    def test_ties_and_validation(self):
        controls = fit_controls([[0, 0, 0]], [[0, 0]])
        np.testing.assert_array_equal(controls['permutation']([[1, 0, 1]]), [[1, 0]])
        np.testing.assert_array_equal(controls['literal']([[1, 0, 1]]), [[1, 1]])
        with self.assertRaises(ValueError):
            controls['copy']([[1]])
        with self.assertRaises(ValueError):
            fit_controls([[1]], [[1, 0]])
        with self.assertRaises(ValueError):
            fit_controls([[1, 0]], [[2]])


if __name__ == '__main__':
    unittest.main()
