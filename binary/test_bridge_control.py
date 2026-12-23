"""Small causal fixtures for the hidden-state and planning tests in 011."""
from itertools import product
import unittest
from unittest.mock import Mock

import numpy as np

import bridge_control as c


class FilterTests(unittest.TestCase):
    def test_action_carries_evidence_to_a_now_hidden_lamp(self):
        table = np.zeros((1, 4, 16), np.int64)
        table[0, 1] = (c.STATES & 1) << 2
        # Only lamps 1 and 2 are visible, both before and after pressing.
        # Button B puts the old first lamp into the unobserved third lamp.
        visible = np.array([[3], [3]])
        readings = np.array([[1], [0]])
        for button, expected in ((0, 0), (1, 4)):
            estimate = c.filter_states(table, np.array([[button]]), visible, readings)
            self.assertEqual(estimate[0], expected)
        # The same final observation no longer implies that lamp 3 is on
        # when the previous observation changes.
        readings[0] = 0
        self.assertEqual(c.filter_states(table, np.array([[1]]), visible, readings)[0], 0)

    def test_merged_states_conserve_mass(self):
        table = np.zeros((2, 4, 16), np.int64)
        table[0, 1] = c.STATES % 2
        table[1, 2] = 13
        prior = np.arange(32).reshape(2, 16)
        result = c._advance(table, prior, np.array([1, 2]))
        np.testing.assert_array_equal(result.sum(axis=1), prior.sum(axis=1))
        np.testing.assert_array_equal(result[0, :2], [56, 64])
        self.assertEqual(result[1, 13], prior[1].sum())

    def test_noise_likelihoods_and_recovery_floor(self):
        prior = np.ones((1, 16), np.int64)
        noisy = c._observe(prior, np.array([3]), np.array([0]), True)
        np.testing.assert_array_equal(noisy[0, :4], 257*np.array([81, 9, 9, 1]))
        # Model predicts state zero with certainty. A surprise clean
        # reading must still leave a nonempty set of hypotheses.
        prior[0, 1:] = 0
        clean = c._observe(prior, np.array([3]), np.array([3]), False)
        np.testing.assert_array_equal(clean[0], (c.STATES & 3) == 3)
        self.assertEqual(clean.argmax(), 3)


class PlanningTests(unittest.TestCase):
    def test_delayed_reward(self):
        # A stays at zero. B must visit state 1 before reaching state 15.
        # Paying one missed lamp now buys three extra matches next press.
        model = np.zeros((1, 4, 16), np.int64)
        model[0, 1, 0] = 1
        model[0, :, 1] = 15
        model[0, :, 15] = 15
        targets = np.array([[0], [15], [15]])
        values = c.action_values(model, targets)
        self.assertEqual(values[0, 0, :, 0].argmax(), 1)
        result = c.planning(model, model, np.array([0]), targets,
                            np.full_like(targets, 3), np.zeros_like(targets))
        scores = result['planning']
        self.assertEqual(scores['dp'], dict(correct=11, n=12))
        self.assertEqual(scores['myopic'], dict(correct=9, n=12))
        self.assertEqual(scores['dp'], scores['open_loop'])

    def test_values_match_exhaustive_action_sequences(self):
        rng = np.random.default_rng(11902)
        model = rng.integers(16, size=(2, 4, 16))
        targets = rng.integers(16, size=(3, 2))
        expected = np.zeros((2, 4, 16), np.int64)
        for i, state in product(range(2), range(16)):
            for sequence in product(range(4), repeat=3):
                current, reward = state, 0
                for t, button in enumerate(sequence):
                    current = model[i, button, current]
                    reward += 4-int(current ^ targets[t, i]).bit_count()
                key = i, sequence[0], state
                expected[key] = max(expected[key], reward)
        np.testing.assert_array_equal(c.action_values(model, targets)[0], expected)

    def test_partial_arms_cannot_see_hidden_start(self):
        # Two starts have identical observations and opposite optimal actions.
        model = np.zeros((2, 4, 16), np.int64)
        model[:, 0, :8] = 15
        model[:, 1, 8:] = 15
        result = c.planning(model, model, np.array([0, 8]), np.array([[15, 15]]),
                            np.array([[3, 3]]), np.array([[0, 0]]))['planning_exact']
        for arm in ('dp', 'truth', 'myopic', 'open_loop'):
            self.assertEqual(result[arm]['correct'], 2)
        for arm in ('partial_dp', 'partial_myopic', 'last_seen'):
            self.assertEqual(result[arm]['correct'], 1)

    def test_open_loop_cannot_see_unexpected_result(self):
        model = np.zeros((1, 4, 16), np.int64)
        model[0, 0, 0] = 1
        model[0, 0, 1] = 3
        model[0, 1, 2] = 3
        truth = model.copy()
        truth[0, 0, 0] = 2
        result = c.planning(truth, model, np.array([0]), np.array([[1], [3]]),
                            np.array([[3], [3]]), np.array([[0], [0]]))['planning_exact']
        self.assertEqual(result['dp']['correct'], 1)
        self.assertEqual(result['open_loop']['correct'], 0)


class PanelTests(unittest.TestCase):
    def test_matched_counts_and_replay(self):
        rng = np.random.default_rng(11903)
        table = rng.integers(16, size=(3, 4, 256))
        reserved = rng.permuted(np.tile(np.arange(192, 256), (3, 1)), axis=1)
        snapshot = table.copy()
        result = c.run(11904, table, table, reserved)
        self.assertEqual(result, c.run(11904, table, table, reserved))
        np.testing.assert_array_equal(table, snapshot)
        sizes = dict(tracking=64, tracking_bits=256, tracking_noisy=64,
                     tracking_noisy_bits=256, forecast=64, planning=4096, planning_exact=1024)
        self.assertCountEqual(result, sizes)
        for group, arms in result.items():
            for v in arms.values():
                self.assertEqual(v['n'], 3*sizes[group])
                self.assertIs(type(v['correct']), int)
                self.assertTrue(0 <= v['correct'] <= v['n'])
            if group.startswith('tracking'):
                self.assertEqual(arms['truth'], arms['filtered'])
            if group.startswith('planning'):
                self.assertEqual(arms['truth'], arms['dp'])
                self.assertEqual(arms['open_loop'], arms['dp'])
        for v in result['forecast'].values():
            self.assertEqual(v['n'], v['correct'])

    def test_bad_panels_and_guard(self):
        table = np.zeros((1, 4, 256), np.int64)
        starts = np.arange(64)[None]
        with self.assertRaises(ValueError):
            c.run(0, table, table, starts % 16)
        with self.assertRaises(ValueError):
            c.run(0, table, table+16, starts)
        with self.assertRaises(ValueError):
            c.run(0, table, table, starts+1)
        with self.assertRaises(TimeoutError):
            c.run(0, table, table, starts, guard=Mock(side_effect=[None, None, TimeoutError()]))


if __name__ == '__main__':
    unittest.main()
