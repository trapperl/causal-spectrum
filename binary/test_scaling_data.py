"""060. Check source coverage, held-out geometries and measurement boundaries."""
import unittest
from unittest.mock import patch

import numpy as np

import free_plan
import scaling_data as data


BASE = 12495944


class ScalingData(unittest.TestCase):
    def test_stratification_and_target_order(self):
        for seed in (BASE, 12400001, 12400342):
            params, source, target = data.split(seed)
            for arr, again in zip((params, source, target), data.split(seed)):
                np.testing.assert_array_equal(arr, again)
            self.assertEqual(params.shape, (3,))
            self.assertEqual(source.shape, (17, 2))
            self.assertEqual(target.shape, (8, 2))
            np.testing.assert_array_equal(source[-1], data.plant.LENGTHS)
            ratios = source/data.plant.LENGTHS
            bins = np.floor((ratios[:-1]-.8)/.025).astype(int)
            for col in bins.T:
                np.testing.assert_array_equal(np.sort(col), np.arange(16))
            self.assertEqual(len(np.unique(bins//4, axis=0)), 16)
            test = target/data.plant.LENGTHS
            distance = np.linalg.norm(test[:, None]-ratios, axis=2)
            self.assertGreaterEqual(distance.min(), .02)
            self.assertTrue(np.all((test[:2] >= .9) & (test[:2] <= 1.1)))
            self.assertGreaterEqual(np.linalg.norm(test[0]-test[1]), .05)
            longer = (test >= 1.23) & (test <= 1.35)
            shorter = (test >= .65) & (test <= .77)
            self.assertTrue(longer[2:4].all() and shorter[4:6].all())
            np.testing.assert_array_equal(longer[6:], np.eye(2, dtype=bool))
            np.testing.assert_array_equal(shorter[6:], ~np.eye(2, dtype=bool))

    def test_source_measurements_and_commands_reconstruct_one_continuous_path(self):
        params, source, target = data.split(BASE)
        with self.assertRaises(ValueError):
            data.observe(BASE, params, target)
        # Intercept exactly what the fitter receives. The target never enters
        # this collection function. Reconstruct the noiseless path for scoring.
        with patch.object(data.learner, 'fit', side_effect=lambda z, u: (z, u)):
            histories, fast = data.observe(BASE, params, source)
        observed, commands = map(np.stack, zip(*histories))
        self.assertEqual(observed.shape, (17, 2401, 4))
        self.assertEqual(commands.shape, (17, 2400))
        self.assertTrue(np.isin(commands, free_plan.TORQUES).all())
        noise = data.stream(BASE, 60004).normal(size=observed.shape)*data.SENSOR/20.
        path = observed-noise
        np.testing.assert_allclose(path[:, 0], np.tile(data.DOWN, (17, 1)), atol=1.e-12)
        nxt = data.plant.step(params, source[:, None], path[:, :-1], commands)
        np.testing.assert_allclose(path[:, 1:], nxt, rtol=0., atol=1.e-10)
        np.testing.assert_array_equal(fast, (data.speed(path) > data.SPEED_LIMIT).any(1))


if __name__ == '__main__':
    unittest.main()
