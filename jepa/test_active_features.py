"""Checks for per-sensor feature tracking on synthetic event matrices."""
import json
import unittest

import numpy as np

from .active_features import measure, subspace_drift
from .count_groups import discover
from .stop_policy import evidence


class ActiveFeaturesTests(unittest.TestCase):
    def test_matches_existing_count_rule(self):
        rng = np.random.default_rng(23)
        x = np.repeat(np.eye(3), 32, axis=0) + rng.normal(0, .05, (96, 3))
        record, state = measure(x)
        fit = discover(x)
        self.assertEqual(record['proposed'], fit.count)
        for key, value in evidence(fit, x).items():
            self.assertAlmostEqual(record[key], value)
        np.testing.assert_array_equal(state.labels, fit.predict(x))
        self.assertEqual(record['rank'], 2)
        for key in ('ari', 'delta', 'drift'):
            self.assertEqual(record[key], 0.)
        for key in ('tail', 'explained'):
            self.assertTrue(0. <= record[key] <= 1.)
        self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)

    def test_subspace_basis_and_rank(self):
        q = np.eye(5)
        a = q[:, :2]
        b = a @ np.array([[.8, .6], [.6, -.8]])
        self.assertAlmostEqual(subspace_drift(a, b), 0.)
        self.assertAlmostEqual(subspace_drift(a, -a), 0.)
        self.assertAlmostEqual(subspace_drift(a, q[:, :3]), .2)
        self.assertAlmostEqual(subspace_drift(a, q[:, 2:]), 1.)
        self.assertAlmostEqual(subspace_drift(a, q[:, :0]), 1.)
        self.assertAlmostEqual(subspace_drift(q[:, :0], q[:, :0]), 0.)

    def test_rotating_wide_features_preserves_event_subspace(self):
        rng = np.random.default_rng(71)
        x = np.repeat(rng.normal(size=(3, 128)), 28, axis=0)
        x += .01*rng.normal(size=x.shape)
        _, state = measure(x)
        rotated = x @ np.linalg.qr(rng.normal(size=(128, 128)))[0] + 5.
        record, _ = measure(rotated, state)
        self.assertEqual(record['proposed'], 3)
        self.assertAlmostEqual(record['drift'], 0.)
        self.assertAlmostEqual(record['ari'], 1.)
        self.assertAlmostEqual(record['delta'], 0.)

    def test_degenerate_then_resolved(self):
        x = np.zeros((96, 2))
        first, state = measure(x)
        self.assertEqual(first['rank'], 0)
        self.assertEqual(first['proposed'], 1)
        self.assertEqual(first['strength'], 0.)
        self.assertEqual(first['explained'], 0.)
        self.assertEqual(first['tail'], 0.)
        record, _ = measure(x, state)
        self.assertEqual(record['ari'], 1.)
        self.assertEqual(record['drift'], 0.)
        json.dumps(record, allow_nan=False)
        x[::2, 0] = 1.
        changed, _ = measure(x, state)
        self.assertEqual(changed['proposed'], 2)
        self.assertEqual(changed['ari'], 0.)
        self.assertEqual(changed['drift'], 1.)
        self.assertEqual(changed['delta'], changed['strength'])
        self.assertGreater(changed['delta'], .5)
        np.testing.assert_array_equal(state.labels, np.zeros(len(x)))

    def test_invalid_and_mismatched_panels(self):
        _, state = measure(np.zeros((10, 3)))
        with self.assertRaises(ValueError):
            measure(np.zeros((11, 3)), state)
        with self.assertRaises(ValueError):
            measure(np.full((10, 3), np.nan))


if __name__ == '__main__':
    unittest.main()
