"""CPU checks on practice worlds and deterministic counterexamples."""
import unittest

import numpy as np

import reference129 as ref
import world129 as world


class Reference(unittest.TestCase):
    def test_perfect_maps_across_futures(self):
        e = world.episode('smoke', 12, 3)
        x, cmds = world.futures('smoke', 12, 3)
        maps = np.stack((e.labels, ~e.labels), axis=1)
        row = ref.rollouts(x, cmds, e.labels, maps)
        for values in row.values():
            self.assertEqual(values.shape, (3, 2, 4))
            self.assertEqual(values.dtype.kind, 'i')
        np.testing.assert_array_equal(row['errors'][:, 0], 0)
        np.testing.assert_array_equal(row['first_hit'][:, 0], row['first_union'][:, 0])
        self.assertTrue((row['errors'][:, 1] > 0).all())
        self.assertTrue((row['errors'] >= row['last']).all())
        # Forecasting a single candidate and trajectory recovers its slice.
        single = ref.rollouts(x[:, 2:3], cmds[:, 2:3], e.labels, maps[:, 1:])
        for k in row:
            np.testing.assert_array_equal(row[k][:, 1, 2], single[k][:, 0, 0])

    def test_exact_endpoint_after_intermediate_misses(self):
        # A single grain visits opposite neighbors on odd steps in the
        # second forecast, then returns to the correct cell on even steps.
        x = np.zeros((1, 2, 24, 24), bool)
        x[0, 0, 0, 0] = True
        cmds = np.zeros((1, 2, world.HORIZON), np.int64)
        truth = np.zeros((1, 24, 24, 2), bool)
        truth[0, 0, -1, 0] = True
        maps = np.repeat(truth[:, None], 3, axis=1)
        maps[0, 1, 0, 0, 0] = True
        maps[0, 2, ..., 0] = True
        row = ref.rollouts(x, cmds, truth, maps)
        np.testing.assert_array_equal(row['first_hit'][0], [[2, 0], [1, 0], [1, 0]])
        np.testing.assert_array_equal(row['first_union'][0], [[2, 0], [3, 0], [3, 0]])
        np.testing.assert_array_equal(row['last'][0], [[0, 0], [0, 0], [2, 0]])
        np.testing.assert_array_equal(row['errors'][0], [[0, 0], [16, 0], [32, 0]])
        with self.assertRaises(ValueError):
            ref.rollouts(x, cmds[..., :-1], truth, maps)

    def test_neighbor_seams_and_immutable_measurements(self):
        known = np.zeros((1, 2, 24, 24, 2), bool)
        positive = np.zeros_like(known)
        known[0, 0, -1, 0, 0] = positive[0, 0, -1, 0, 0] = True
        known[0, 0, 1, -1, 0] = True
        p = ref.neighbors(known, positive)
        np.testing.assert_array_equal(p[known], positive[known])
        self.assertAlmostEqual(p[0, 0, 0, 0, 0], 3/5)
        np.testing.assert_array_equal(p[0, 1], .5)
        np.testing.assert_array_equal(p[..., 1], .5)
        np.testing.assert_array_equal(ref.neighbors(known, positive | ~known), p)

    def test_practice_controls_and_ceiling(self):
        with self.assertRaises(ValueError):
            ref.practice('invalid')
        report = ref.practice('stress', 4, 4)
        self.assertEqual(report['candidates'], 32)
        ceiling = report['impossible_oracle_all_replies_and_future']
        self.assertEqual(set(report['controls']), {'count', 'variance', 'random'})
        for row in report['controls'].values():
            self.assertGreaterEqual(row['mean_errors'], ceiling['mean_errors'])
            self.assertTrue(0 <= row['cell_accuracy'] <= 1)
