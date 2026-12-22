"""The optimized rule must agree with the established matcher."""
import unittest
import numpy as np

from .assoc_match import terms
from .motion_experiment import choice, fixed, score
from .motion_train import ALL
from .motion_world import move


class MotionScoringTests(unittest.TestCase):
    def test_equivalence(self):
        rng = np.random.default_rng(731)
        keys = np.linalg.qr(rng.normal(size=(19, 30, 2)))[0]
        keys[0] = 0
        keys[1, :, 1] = 0
        moments = rng.normal(size=(19, 14)) + 1j*rng.normal(size=(19, 14))
        for m in range(3, 17):
            values = score(keys[:12], moments[:12], keys[12:], moments[12], m)
            for i, plane in enumerate(keys[12:]):
                overlap, agreement = terms(keys[:12], moments[:12, m-3], plane, moments[12, m-3], m)
                np.testing.assert_allclose(values[i], overlap * agreement, atol=1.e-12)

    def test_inverse(self):
        x = np.arange(512).reshape(2, 256)
        views = np.stack([move(x, *q).T for q in ALL])
        for i, group in enumerate(fixed(views)):
            np.testing.assert_array_equal(group[i].T, x)

    def test_ties_and_diagnostic_labels(self):
        tokens = ['a', 'b', 'a']
        v = np.array([[.2, .5, .7], [.1, .2, .3]])
        self.assertEqual(choice(tokens, v, [3, 5]), ('a', .7, 3))
        self.assertEqual(choice(tokens, v, [-1, 2]), ('a', .7, -1))
        v[1, 0] = .7
        self.assertEqual(choice(tokens, v, [1, 2]), ('a', .7, -1))
        v[0, 1] = .7
        self.assertIsNone(choice(tokens, v, [1, 2])[0])
