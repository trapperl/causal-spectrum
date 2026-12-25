"""136. Integer boosting checks using synthetic features only."""
from fractions import Fraction
import json
from unittest import TestCase

import numpy as np

import trees136 as t


class Trees(TestCase):
    def test_signed_even_rounding(self):
        for n in range(-44, 45):
            for d in range(1, 12):
                self.assertEqual(t._rounded(n, d), round(Fraction(n, d)))

    def test_small_or_constant(self):
        x = np.array([[10], [33], [7]])
        y = np.array([1, -1, 1])
        model = t.fit(x, y)
        self.assertEqual(model['mean'], 85)
        self.assertEqual(model['trees'], [0]*32)
        for predict in (t.predict, t.reference):
            np.testing.assert_array_equal(predict(model, x), [85]*3)
            self.assertEqual(predict(model, x[:0]).shape, (0,))
        self.assertEqual(t.fit(np.zeros((96, 2), int), np.arange(96))['trees'], [0]*32)
        self.assertEqual(t.fit(np.arange(96)[:, None], np.zeros(96, int))['trees'], [0]*32)

    def test_minimum_leaf_and_feature_tie(self):
        y = np.repeat([-t.MAX_ERROR, t.MAX_ERROR], t.MIN_LEAF)
        x = np.stack((y > 0, y > 0, y < 0), axis=1).astype(np.uint16)
        model = t.fit(x, y)
        first = t.MAX_ERROR*t.SCALE//8
        self.assertEqual(model['trees'][0], [0, 0, -first, first])
        self.assertTrue((np.sign(t.predict(model, x)) == np.sign(y)).all())
        self.assertTrue(all(type(v) is int for v in t.fit(x[:-1], y[:-1])['trees']))

    def test_low_threshold_wins_equal_positive_gains(self):
        x = np.repeat([1, 2, 3], 48)[:, None]
        y = np.repeat([5, -2, 5], 48)
        self.assertEqual(t.fit(x, y)['trees'][0][:2], [0, 1])

    def test_quantile_positions(self):
        x = np.arange(1024)
        np.testing.assert_array_equal(t._cuts(x), np.arange(63, 1023, 64))
        # The first target rank is 64 and lies midway between 54 and 74.
        x = np.repeat(np.arange(4), [54, 20, 630, 320])
        np.testing.assert_array_equal(t._cuts(x), [0, 1, 2])

    def test_exact_score_and_replay(self):
        rng = np.random.default_rng(22136)
        x = rng.integers(0, 65536, size=(512, 6))
        y = rng.integers(-9216, 9217, size=len(x))
        model = t.fit(x, y)
        self.assertEqual(model, json.loads(json.dumps(model)))
        order = rng.permutation(len(x))
        self.assertEqual(model, t.fit(x[order], y[order]))
        np.testing.assert_array_equal(t.predict(model, x), t.reference(model, x))
        # Independently maximize the sum of the two children’s fitted sums
        # of squares, including gains whose products exceed 64 bits.
        best, split = Fraction(sum(map(int, y))**2, len(y)), None
        for j in range(x.shape[1]):
            for cut in t._cuts(x[:, j]):
                left = x[:, j] <= cut
                score = sum(Fraction(sum(map(int, y[z]))**2, int(z.sum())) for z in (left, ~left))
                if score > best:
                    best, split = score, [j, int(cut)]
        self.assertEqual(model['trees'][0][:2], split)

    def test_bounds_and_malformed_input(self):
        x = np.array([[0], [65535]])
        y = np.array([-9216, 9216])
        model = t.fit(x, y)
        for bad in [x.astype(float), x-1, x+1, x[:, :0], x.ravel()]:
            with self.assertRaises(ValueError):
                t.fit(bad, y)
        for bad in [y[:-1], y.astype(float), y+1, y-1, np.array([0, 2**64-1], np.uint64)]:
            with self.assertRaises(ValueError):
                t.fit(x, bad)
        with self.assertRaises(ValueError):
            t.fit(x[:0], y[:0])
        with self.assertRaises(ValueError):
            t.predict(model, np.tile(x, 2))
        for bad in [1 << 64, [1, 3, 0, 1], [0, -1, 0, 1], [0, 0, 1]]:
            model['trees'][0] = bad
            for predict in (t.predict, t.reference):
                with self.assertRaises(ValueError):
                    predict(model, x)
