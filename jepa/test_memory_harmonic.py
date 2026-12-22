"""Checks for phase invariance and the supported harmonic range."""
import json
import unittest

import numpy as np

from .memory_harmonic import harmonic, harmonic_modes


def circle(n):
    theta = 2*np.pi*np.arange(n)/n
    return np.column_stack((np.cos(theta), np.sin(theta)))


class HarmonicTests(unittest.TestCase):
    def test_regular_polygons_choose_fundamental(self):
        for k in range(3, 17):
            with self.subTest(k=k):
                result = harmonic(np.repeat(circle(k), 5, axis=0))
                self.assertEqual(result['frequency'], k)
                self.assertAlmostEqual(result['harmonic'], 1.)
                self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_uniform_angles_have_no_concentration(self):
        self.assertLess(harmonic(circle(257))['harmonic'], 1.e-12)
        self.assertLess(harmonic(circle(17))['harmonic'], 1.e-12)

    def test_wide_hidden_features_rotation_and_translation(self):
        rng = np.random.default_rng(958)
        w = rng.normal(size=(2, 64))
        x = np.repeat(circle(8), 5, axis=0) @ w + .05*rng.normal(size=(40, 64))
        q = np.linalg.qr(rng.normal(size=(64, 64)))[0]
        original = harmonic(x)
        changed = harmonic((x @ q + rng.normal(size=64))[rng.permutation(len(x))])
        self.assertEqual(original['frequency'], 8)
        self.assertEqual(changed['frequency'], original['frequency'])
        self.assertAlmostEqual(changed['harmonic'], original['harmonic'], places=10)
        self.assertGreater(original['harmonic'], .97)

    def test_modes_ignore_reflection_and_points_at_origin(self):
        u = circle(5)*np.sqrt(2./5)
        reflection = np.array([[.6, .8], [.8, -.6]])
        modes = np.vstack((u @ reflection, [0., 0.]))
        result = harmonic_modes(modes)
        self.assertEqual(result['frequency'], 5)
        self.assertAlmostEqual(result['harmonic'], 1.)

    def test_matches_svd_and_phase_mean(self):
        rng = np.random.default_rng(317)
        for shape in ((50, 6), (17, 48)):
            x = rng.normal(size=shape)
            u, _, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
            theta = np.arctan2(u[:, 1], u[:, 0])
            amplitudes = [abs(np.exp(1j*m*theta).mean()) for m in range(3, 17)]
            result = harmonic(x)
            self.assertAlmostEqual(result['harmonic'], max(amplitudes), places=10)
            self.assertEqual(result['frequency'], 3 + np.argmax(amplitudes))

    def test_no_resolvable_plane(self):
        for x in (np.zeros((0, 2)), np.ones((16, 5)), np.ones((2, 8)),
                  np.arange(12)[:, None], np.outer(np.arange(18), [2., -1., 3.]),
                  np.outer(np.arange(5), np.arange(9))):
            self.assertEqual(harmonic(x), dict(harmonic=0., frequency=0))

    def test_invalid_inputs(self):
        for x in (np.ones(8), np.full((5, 2), np.nan)):
            with self.assertRaises(ValueError):
                harmonic(x)
        with self.assertRaises(ValueError):
            harmonic_modes(np.ones((5, 3)))


if __name__ == '__main__':
    unittest.main()
