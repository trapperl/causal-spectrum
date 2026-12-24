"""Check 121's development-only marginal calibration against explicit events."""
from unittest import TestCase

import numpy as np

import calibration121 as study


class Calibration(TestCase):
    def test_boundaries_ties_and_obstacles(self):
        p = np.array([[[0., 1., .5, 1e-6, .99999999, .2]]])
        y = np.array([[[[1, 1, 1, 1, 0, 1]], [[0, 0, 1, 0, 0, 1]]]])
        free = np.array([[True]*5+[False]])
        bins, _, _ = study._measure(p, y, free)
        self.assertEqual(bins[:, 0].sum(), 10)
        np.testing.assert_array_equal(bins[:2], [[2, 0, 1], [2, 0, 1]])
        np.testing.assert_allclose(bins[2], [4, 2.02e-6, 3])
        np.testing.assert_array_equal(bins[-1], [2, 1, 2])

    def test_explicit_free_site_scores(self):
        rng = np.random.default_rng(120)
        p = rng.random((2, 5, 6))
        p[:, 0, :3] = (0., 1., .00003)
        y = rng.integers(2, size=(2, 16, 5, 6))
        free = np.ones((5, 6), bool)
        free[:, -1] = False
        bins, raw, losses = study._measure(p, y, free)
        z, actual = p[:, None, free], y[:, :, free]
        self.assertAlmostEqual(raw, np.mean((z-actual)**2))
        self.assertEqual(bins[:, 2].sum(), np.count_nonzero((z > .5) != actual))
        for floor, scores in zip(study.FLOORS, losses, strict=True):
            clipped = z.clip(floor, 1-floor)
            expected = (np.mean((clipped-actual)**2),
                        -np.log(np.where(actual, clipped, 1-clipped)).mean(),
                        -np.log(np.where(actual, z, 1-z).clip(floor, 1)).mean())
            np.testing.assert_allclose(scores, expected, rtol=1e-12)

    def test_world_paired_standard_error_and_empty_bins(self):
        p = np.array([[[0.]]])
        worlds = [study._measure(p, np.full((1, 16, 1, 1), value), p[0] == 0)
                  for value in (True, False)]
        row = study._summary(4, worlds)
        self.assertIsNone(row['bins'][1]['observed'])
        self.assertEqual(row['bins'][0]['observed'], .5)
        self.assertEqual(row['floors'][0]['ranking_loss']['delta_se'], 0.)
        cost = row['floors'][-1]['ranking_loss']
        self.assertAlmostEqual(cost['delta'], -.5*np.log(1e4))
        self.assertAlmostEqual(cost['delta_se'], .5*np.log(1e4))

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            study._measure(np.array([[[1.01]]]), np.ones((1, 2, 1, 1)), np.ones((1, 1), bool))
