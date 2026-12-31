"""CPU checks of signed profile equivalence and cut-local partner lookup."""
import unittest

import numpy as np

from .profiles import exact_pairs, signed_groups


class SignedProfiles(unittest.TestCase):
    def test_same_as_dense_signed_walk(self):
        rng = np.random.default_rng(179)
        a = rng.integers(-5, 6, (9, 10)).astype(np.float32)
        a[:, 3] = 0
        a[6] = 0
        x = np.column_stack((a, -a, a*3, -a*7))
        groups = signed_groups(x)
        m = np.column_stack((x.T.clip(min=0), (-x.T).clip(min=0))).astype(np.float64)
        active = np.flatnonzero(m.sum(axis=1))
        np.testing.assert_array_equal(active, np.flatnonzero(groups >= 0))
        m = m[active]
        # Append the sign-swapped version and form G = W D_r^-1 directly.
        m = np.vstack((m, np.roll(m, len(x), axis=1)))
        m = m[:, m.sum(axis=0) > 0]
        inv = np.diag(1/m.sum(axis=1))
        gram = inv @ m @ np.diag(1/m.sum(axis=0)) @ m.T @ inv
        d = np.diag(gram)
        same = np.abs(d[:, None] + d[None, :] - 2*gram) < 1e-12
        s = len(active)
        g = groups[active]
        np.testing.assert_array_equal(g[:, None] == g, same[:s, :s] | same[:s, s:])

    def test_zero_signs_rational_ratio_and_changing_survivors(self):
        a = np.array([0., 2., -2., -0., -1.], dtype=np.float32)
        x = np.column_stack((a, 3*a, -a, -3*a, a*a, a*0, a*0))
        x[0, 1] = -0.
        original = x.copy()
        g = signed_groups(x)
        self.assertTrue(np.all(g[:4] == g[0]))
        self.assertNotEqual(g[4], g[0])
        np.testing.assert_array_equal(g[-2:], -1)
        energy = np.array([1, 3, 2, 3, 8, 0, 0])
        for removed, survivors, expected in (
                ([5, 0, 4], [3, 2, 1, 6], ([0], [1], [1/3])),
                ([5, 1, 0, 4], [6, 2, 3], ([1, 0], [3, 3], [-1., -1/3])),
                ([1, 0, 3, 4, 5], [2, 6], ([1, 0, 3], [2, 2, 2], [-3., -1., 3.])),
                ([0, 1, 2, 3], [4, 5, 6], ([], [], []))):
            result = exact_pairs(x, g, removed, survivors, energy)
            for actual, want in zip(result, expected):
                np.testing.assert_array_equal(actual, want)
            self.assertEqual(result[2].dtype, np.float64)
        np.testing.assert_array_equal(x, original)

    def test_float32_normalization_collides(self):
        n = 2**24
        x = np.array([[n, n-1], [n-1, n-2]], dtype=np.float32)
        self.assertEqual(*list(x[1] / x[0]))
        groups = signed_groups(x)
        self.assertNotEqual(*list(groups))

    def test_extreme_activations(self):
        tiny, huge = np.finfo(np.float32).smallest_subnormal, np.finfo(np.float32).max
        x = np.array([[tiny, -huge, huge, huge], [0, 0, tiny, -tiny]], np.float32)
        with np.errstate(all="raise"):
            g = signed_groups(x)
            self.assertEqual(len(set(g)), 3)
            d, r, ratio = exact_pairs(x, g, [1, 2], [0, 3], np.ones(4))
            np.testing.assert_array_equal(d, [1])
            np.testing.assert_array_equal(r, [0])
            np.testing.assert_array_equal(ratio, [-float(huge)/float(tiny)])

    def test_width_and_silence(self):
        x = np.zeros((9, 25_600), np.float32)
        x[3, [0, 1, 24_064]] = [1, -7, 5]
        g = signed_groups(x)
        energy = np.ones(len(g))
        for cut, winner in ((1, 1), (24_064, 24_064)):
            d, r, _ = exact_pairs(x, g, np.arange(cut), np.arange(cut, len(g)), energy)
            self.assertEqual(d[0], 0)
            self.assertTrue(np.all(r == winner))
            self.assertFalse(np.any(g[d] < 0))

    def test_invalid_profiles(self):
        for x in (np.zeros((0, 4)), np.zeros(3), [[np.inf]], [[np.nan]], [[1 + 2.**-29]]):
            with self.assertRaises(ValueError):
                signed_groups(x)
