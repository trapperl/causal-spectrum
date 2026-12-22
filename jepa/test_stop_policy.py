"""Check causal access to observations, repeatability targets and view costs."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .count_groups import Partition, discover
from .stop_events import event_choice, run_events
from .stop_policy import (STAGES, calibration_target, decide, evidence,
                          learn_threshold, observe)
from .stop_world import N, prefixes, scene, test_layouts as stop_layouts


def two_clouds():
    return np.repeat([[-1., 0.], [1., 0.]], 32, axis=0)


def two_centers():
    return Partition(np.zeros(2), np.eye(2), np.array([[-1., 0.], [1., 0.]]),
                     2., .1, np.array([1., .9, .1]))


class StopPolicyTests(unittest.TestCase):
    def test_no_lookahead(self):
        x = two_clouds()

        def stream():
            yield 1, np.zeros_like(x)
            yield 2, x
            self.fail('A later observation was requested after commitment')

        choice, history = observe(stream(), .5)
        self.assertEqual((choice.views, choice.count), (2, 2))
        self.assertEqual([row['accepted'] for row in history], [False, True])
        for later in (np.zeros_like(x), x[::-1]):
            choice, _ = observe(iter([(1, x), (2, later)]), .5)
            self.assertEqual((choice.views, choice.count), (1, 2))
            np.testing.assert_array_equal(choice.features, x)

    def test_abstention_and_input_checks(self):
        x = np.ones((64, 2))
        choice, history = observe(((t, x) for t in STAGES), .5)
        self.assertEqual(choice.views, 8)
        self.assertIsNone(choice.count)
        self.assertEqual([r['views'] for r in history], [1, 2, 4, 8])
        self.assertTrue(all(r['strength'] == 0 and not r['accepted'] for r in history))
        with self.assertRaises(ValueError):
            observe(iter([(2, x)]), .5)
        for threshold in (0., 1.1, np.nan):
            with self.assertRaises(ValueError):
                decide(x, 1, threshold)

    def test_global_and_local_evidence(self):
        x, model = two_clouds(), two_centers()
        self.assertAlmostEqual(evidence(model, x)['strength'], .8)
        self.assertEqual(evidence(model, x[:36])['strength'], 0.)  # Only four on right
        model.eigenvalues[2] = model.eigenvalues[1]
        self.assertEqual(evidence(model, x)['strength'], 0.)
        model.eigenvalues[2] = .1
        model.centers[1] = model.centers[0]
        self.assertEqual(evidence(model, x)['strength'], 0.)

    def test_repeatability_ignores_names(self):
        model, x = two_centers(), two_clouds()
        ids = model.predict(x)
        result = calibration_target(model, x, model, 10 - 4*ids)
        self.assertTrue(result['reproduced'])
        self.assertEqual(result['agreement'], 1.)
        self.assertFalse(calibration_target(model, x, model, np.arange(64)%2)['reproduced'])
        single = discover(np.ones_like(x))
        self.assertFalse(calibration_target(single, x, single, single.predict(x))['reproduced'])

    def test_threshold_prefers_higher_cutoff_at_equal_cost(self):
        # At .3, FPR=.5 and FNR=0. At .9, FPR=0 and FNR=1.
        rows = [dict(strength=s, reproduced=y) for s, y in
                [(.2, False), (.4, True), (.6, True), (.8, False)]]
        fit = learn_threshold(rows)
        self.assertAlmostEqual(fit['threshold'], .9)
        self.assertEqual(fit['false_positive_rate'], 0.)
        rows[-1]['reproduced'] = True
        fit = learn_threshold(rows)
        self.assertAlmostEqual(fit['threshold'], .3)
        self.assertEqual(fit['false_negative_rate'], 0.)
        with self.assertRaises(ValueError):
            learn_threshold(rows[1:])


class StopWorldTests(unittest.TestCase):
    def test_fresh_layouts_and_draws(self):
        codes = np.random.default_rng(104729).permutation(16**4)[:1536]
        old = (codes[:, None] // (16 ** np.arange(4))) % 16
        layouts = stop_layouts()
        self.assertEqual(layouts.shape, (128, 4))
        self.assertEqual(len(np.unique(np.vstack([old, layouts]), axis=0)), 1664)
        a = scene(11, 0, 'regular', 3, 1)
        b = scene(11, 0, 'regular', 3, 2)
        self.assertEqual(a[0].shape, (2*N, 256))
        self.assertEqual(len(np.unique(a[1], axis=0)), 3)
        self.assertFalse(np.array_equal(a[1], b[1]))
        continuous = scene(11, 0, 'continuous', None, 2)
        self.assertIsNone(continuous[2])
        self.assertEqual(len(np.unique(continuous[1], axis=0)), 2*N)

    def test_prefixes_are_lazy_means(self):
        x = np.ones((2, 2))
        rng = Mock()
        rng.standard_normal.side_effect = [x*i for i in range(1, 9)]
        with patch('jepa.stop_world.hidden', side_effect=lambda _, frame: frame):
            stream = prefixes(None, 2*x, 3*x, 1., rng)
            for t in STAGES:
                view, features = next(stream)
                self.assertEqual(view, t)
                self.assertEqual(rng.standard_normal.call_count, t)
                np.testing.assert_allclose(features, (3 + (t+1)/2) * x)


class EventTests(unittest.TestCase):
    def test_ambiguous_event_waits(self):
        x = np.array([[0., 0.], [.4, 0.], [1.8, 0.]])
        _, accepted = event_choice(two_centers(), x)
        np.testing.assert_array_equal(accepted, [False, True, False])
        _, accepted = event_choice(discover(np.ones((32, 2))), x)
        self.assertFalse(accepted.any())

    def test_commitment_locks_and_unresolved_events_pay_full_cost(self):
        # Each event reaches a center for the first time at a different stage.
        frames = np.zeros((8, 5, 2))
        frames[0, 0, 0] = -1.
        frames[1:, 0, 0] = 1.  # Would reverse event zero if commitment were mutable
        for event, t in enumerate((2, 4, 8), start=1):
            frames[t-1, event, 0] = t
        rng = Mock()
        rng.standard_normal.side_effect = list(frames)
        empty = np.zeros((5, 2))
        train_labels = np.repeat([42, 11], 32)
        with patch('jepa.stop_events.hidden', side_effect=lambda _, x: x):
            scores = run_events(two_centers(), two_clouds(), train_labels, None,
                                empty, empty, [42, 11, 11, 11, 11], 1., rng)
        adaptive = scores['adaptive']
        self.assertEqual(adaptive['stops'], {'1': 1, '2': 1, '4': 1, '8': 1})
        self.assertEqual(adaptive['views'], 1+2+4+8+8)
        self.assertEqual((adaptive['correct'], adaptive['wrong'], adaptive['abstain']),
                         (4, 0, 1))
        for key, frames in [('one', 1), ('four', 4), ('eight', 8)]:
            self.assertEqual(scores[key]['views'], frames*5)
            self.assertEqual(scores[key]['abstain'], 0)
        self.assertGreaterEqual(scores['eight']['wrong'], 1)
