"""Checks that the multigroup generator and scoring panels respect the protocol."""
import unittest

import numpy as np

from .count_experiment import N_TRAIN, N_TEST, connected_count, observations, patterns, test_layouts
from .count_groups import discover
from .count_metrics import score
from .count_stress import samples


class CountExperimentTests(unittest.TestCase):
    def test_equal_rank_energy_and_brightness(self):
        for count in [3, 4, 5, 8]:
            p = patterns(11, 0, count)
            self.assertEqual(p.shape, (count, 256))
            np.testing.assert_allclose(p.sum(axis=1), 0., atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(p, axis=1), 2.)
            self.assertEqual(np.linalg.matrix_rank(p-p.mean(0), tol=1.e-8), 2)

    def test_fresh_scenes_fixed_size_and_noise(self):
        codes = np.random.default_rng(104729).permutation(16**4)[:1408]
        old = (codes[:, None] // (16 ** np.arange(4))) % 16
        self.assertEqual(len(np.unique(np.vstack([old, test_layouts()]), axis=0)), 1536)
        a = observations(11, 2, 3)
        b = observations(11, 2, 8)
        for i in (0, 2):
            np.testing.assert_array_equal(a[i], b[i])
        for data in (a,b):
            self.assertEqual(data[0].shape, (N_TRAIN+N_TEST, 256))

    def test_end_to_end_held_out(self):
        _, clean, noise, truth = observations(22, 0, 4)
        x = clean + .1 * noise
        model = discover(x[:N_TRAIN])
        pred = model.predict(x)
        result = score(truth[:N_TRAIN], truth[N_TRAIN:], pred[:N_TRAIN], pred[N_TRAIN:])
        self.assertEqual(model.count, 4)
        self.assertEqual(result['ari'], 1.)

    def test_legacy_and_continuous_control(self):
        self.assertEqual(connected_count(np.eye(6)), 6)
        self.assertEqual(connected_count(np.ones((6, 4))), 1)
        _, change, _, truth = samples(11, 0, None)
        self.assertIsNone(truth)
        self.assertEqual(len(np.unique(change, axis=0)), N_TRAIN+N_TEST)
