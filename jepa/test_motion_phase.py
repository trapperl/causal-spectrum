"""Test angular identification and its limits on independent panel coordinates."""
import unittest

import numpy as np

from .assoc_features import sketch
from .assoc_match import terms
from .motion_phase import offsets, summary


def sample(degrees, basis):
    angles = np.radians(degrees + np.arange(8)*45.)
    rows = np.column_stack((np.cos(angles), np.sin(angles))) @ basis
    z = rows[:, 0] + 1j*rows[:, 1]
    return np.mean(z**8)


class MotionPhaseTests(unittest.TestCase):
    def test_sign_symmetry_and_arbitrary_reflections(self):
        rng = np.random.default_rng(1926)
        for shift, recovered in ((0, 0), (11.25, 11.25), (-11.25, 11.25),
                                 (45, 0), (78, 12), (22.5, 22.5)):
            for pair in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                t = rng.random(2)*np.pi
                old, new = [np.array([[np.cos(x), np.sin(x)],
                                      [-np.sin(x), np.cos(x)]]) @ np.diag([1, s])
                            for x, s in zip(t, pair)]
                a, b = sample(0., old), sample(shift, new)
                p, mag, deg = offsets(old[None], np.array([a]), new, b, 8)
                np.testing.assert_allclose(deg, recovered, atol=1.e-10)
                np.testing.assert_allclose(mag, 1.)
                np.testing.assert_allclose(p, np.cos(8*np.radians(shift)), atol=1.e-10)

    def test_scores_match_existing_rule(self):
        rng = np.random.default_rng(5489)
        keys = [sketch(rng.normal(size=(100, 12))) for _ in range(11)]
        old, moments, _ = (np.stack(x) for x in zip(*keys[:-1]))
        new, latest, _ = keys[-1]
        for m in range(3, 17):
            a, b = moments[:, m-3], latest[m-3]
            phase, mag, deg = offsets(old, a, new, b, m)
            overlap, agreement = terms(old, a, new, b, m)
            np.testing.assert_allclose(phase, overlap * agreement)
            np.testing.assert_allclose(mag, overlap * abs(a) * abs(b))
            np.testing.assert_allclose(phase, mag*np.cos(m*np.radians(deg)), atol=1.e-12)

    def test_undefined_phase_is_not_zero(self):
        old = np.array([np.eye(3)[:, :2], np.eye(3)[:, 1:]])
        _, _, deg = offsets(old, np.array([0., 1.]), old[0], 1., 8)
        self.assertEqual(summary(deg, 0.), dict(n=2, resolved=0))
        with self.assertRaises(ValueError):
            offsets(old, np.array([1., 1.]), old[0], 1., 0)
