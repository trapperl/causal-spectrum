"""Exhaustive checks of the causal split and hidden Boolean dynamics."""
from collections import Counter
from itertools import combinations
import unittest

import numpy as np

import logic_world as w


class LogicWorldTests(unittest.TestCase):
    def test_disjoint_parities_and_marginals(self):
        for seed in w.SEEDS:
            train, test = w.split(seed)
            self.assertEqual(len(np.unique(np.vstack([train, test]), axis=0)), 256)
            for i, rows in enumerate((train, test)):
                self.assertEqual(rows.dtype, np.uint8)
                self.assertEqual(rows.shape, (128, 8))
                self.assertTrue(np.all(np.bitwise_xor.reduce(rows, axis=1) == (seed + i) % 2))
                for size in range(1, 7):
                    for cols in combinations(range(w.WIDTH), size):
                        codes = rows[:, cols] @ (1 << np.arange(size))
                        counts = np.bincount(codes, minlength=1 << size)
                        self.assertTrue(np.all(counts == 128 >> size))

    def test_reversibility_and_minimal_supports(self):
        for seed in w.SEEDS:
            x = np.vstack(w.split(seed))
            original = x.copy()
            widths = Counter()
            for action in range(w.ACTIONS):
                out = w.step(seed, x, action)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(out.shape, x.shape)
                self.assertEqual(len(np.unique(out, axis=0)), 256)
                np.testing.assert_array_equal(out.sum(1) % 2, x.sum(1) % 2)
                flips = []
                for j in range(w.WIDTH):
                    changed = x.copy()
                    changed[:, j] ^= 1
                    flips.append((w.step(seed, changed, action) != out).any(0))
                observed = [tuple(np.flatnonzero(row)) for row in np.array(flips).T]
                self.assertEqual(observed, w.supports(seed, action))
                widths.update(map(len, observed))
            self.assertEqual(widths, {1: 16, 2: 4, 3: 12})
            np.testing.assert_array_equal(x, original)

    def test_invalid_inputs(self):
        x = w.split(11)[0]
        for invalid in (-1, w.ACTIONS, 1.5):
            with self.assertRaises(ValueError):
                w.step(11, x, invalid)
        for invalid in (x[0], x[:, :-1], x+2):
            with self.assertRaises(ValueError):
                w.step(11, invalid, 0)


if __name__ == '__main__':
    unittest.main()
