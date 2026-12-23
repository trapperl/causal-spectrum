"""Independent checks on the matched factorial comparison."""
from itertools import product
import json
import unittest

import numpy as np

from sense_pairs import summarize


class PairTests(unittest.TestCase):
    def setUp(self):
        self.x = np.tile(np.array(list(product((0, 1), repeat=3)), dtype=np.uint8), (2, 1))
        self.g = np.repeat([23, -5], 8)
        self.y = np.array([[row[1 + int(row[0])], sum(map(int, row)) % 2]
                           for row in self.x], dtype=np.int8)

    def test_perfect_predictions_and_shuffled_rows(self):
        order = np.random.default_rng(2026).permutation(len(self.x))
        result = summarize(self.x[order], self.g[order], self.y[order])
        self.assertEqual(result, json.loads(json.dumps(summarize(self.x, self.g, self.y))))
        for label, change in (('selector', 4), ('parity', 8)):
            self.assertEqual(set(result[label]), {'audio', 'vision', 'touch'})
            for stats in result[label].values():
                self.assertEqual(stats, dict(pairs=8, both_right=8, unresolved=0,
                    expected_change=change, expected_steady=8-change,
                    change_changed=change, change_steady=0, change_unresolved=0,
                    steady_changed=0, steady_steady=8-change, steady_unresolved=0))

    def test_constant_and_inverted_predictions(self):
        steady = summarize(self.x, self.g, np.zeros_like(self.y))
        inverted = summarize(self.x, self.g, self.y ^ 1)
        for sense in ('vision', 'audio', 'touch'):
            self.assertEqual(steady['selector'][sense]['both_right'], 2)
            self.assertEqual(steady['selector'][sense]['change_steady'], 4)
            self.assertEqual(steady['parity'][sense]['change_steady'], 8)
            self.assertEqual(inverted['parity'][sense]['change_changed'], 8)
            self.assertEqual(inverted['parity'][sense]['both_right'], 0)

    def test_withheld_pairs_and_group_isolation(self):
        self.y[:8] = -1
        self.y[8, 0] = -1
        result = summarize(self.x, self.g, self.y)
        self.assertEqual(result['selector']['audio']['change_unresolved'], 3)
        self.assertEqual(result['selector']['touch']['steady_unresolved'], 3)
        for sense in ('vision', 'audio', 'touch'):
            self.assertEqual(result['parity'][sense]['unresolved'], 4)
            self.assertEqual(result['selector'][sense]['unresolved'], 5)
            self.assertEqual(result['selector'][sense]['both_right'], 3)

    def test_malformed(self):
        x, g, y = self.x, self.g, self.y
        duplicate = x.copy()
        duplicate[1] = duplicate[0]
        for bad in [(x[:0], g[:0], y[:0]), (x[:, :2], g, y), (x*2, g, y),
                    (x, g[:-1], y), (x, g.astype(float), y), (x, g*0, y),
                    (duplicate, g, y), (x, g, y[:, :1]), (x, g, y*2),
                    (x, g, y.astype(float)), (x, g, y-2)]:
            with self.assertRaises(ValueError):
                summarize(*bad)


if __name__ == '__main__':
    unittest.main()
