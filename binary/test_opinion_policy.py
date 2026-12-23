"""Information boundaries, effort prices and tie behavior for second opinions."""
import unittest

import numpy as np

from night_policy import DEFER, KEEP
from opinion_policy import (ASK, BASE, OLD, INVERT, _choices, decide, encode, fit,
                            penalties, select_fixed)


class OpinionPolicyTests(unittest.TestCase):
    def test_bin_encoding_and_unpaid_readings(self):
        rng = np.random.default_rng(89100)
        actions = np.repeat(np.arange(5), 17)
        disagreement = np.tile(np.arange(17), 5)
        prior = rng.integers(2, size=(85, 7), dtype=np.int8)
        replies = rng.integers(2, size=(85, 7), dtype=np.int8)
        states = encode(actions, disagreement, prior, replies)
        for t in range(8):
            expected = [40*a + 8*((d+2)//4) + np.count_nonzero(p[:t] != r[:t])
                        for a, d, p, r in zip(actions, disagreement, prior, replies)]
            np.testing.assert_array_equal(states[:, t], expected)
            changed = replies.copy()
            changed[:, t:] ^= 1
            replay = encode(actions, disagreement, prior, changed)
            np.testing.assert_array_equal(states[:, :t+1], replay[:, :t+1])
        with self.assertRaises(ValueError):
            encode(actions, disagreement, prior, replies[:, :6])

    def test_audit_and_feedback_penalties_include_abstention(self):
        actions = np.array([KEEP, DEFER, DEFER])
        errors = np.array([[1, 31], [0, 0], [32, 32]], np.int8)
        expected = [[32, 992, 32, 352], [352, 0, 1024, 352], [352, 1024, 0, 352]]
        for width, scale in [(32, 1), (64, 2)]:
            np.testing.assert_array_equal(penalties(actions, errors*scale, width), expected)
        with self.assertRaises(ValueError):
            penalties(actions, errors, 16)

    def test_wait_only_for_informative_prefix_and_charge_for_each_check(self):
        # Half the episodes start with a reliable rule. The rest begin with
        # a deferral and cannot be disambiguated before the sixth response.
        group = np.repeat([0, 1, 2], 64)
        actions = np.where(group == 0, KEEP, DEFER)
        errors = np.column_stack([np.zeros_like(group), 32*(group == 2)])
        loss = penalties(actions, errors, 32)
        prior = np.zeros((len(group), 7), dtype=np.int8)
        reports = prior.copy()
        reports[group == 2, 5] = 1
        states = encode(actions, np.zeros_like(group), prior, reports)
        for price in (0, 16, 64):
            model = fit(states, loss, price)
            terminal, taken = decide(model['adaptive'], states)
            if price < 64:
                np.testing.assert_array_equal(terminal, np.choose(group, [BASE, OLD, INVERT]))
                np.testing.assert_array_equal(taken, 6*(group != 0))
                # Future states are deliberately out of range. Access would fail.
                masked = np.where(np.arange(8) <= taken[:, None], states, 999)
                np.testing.assert_array_equal(decide(model['adaptive'], masked), (terminal, taken))
            else:
                np.testing.assert_array_equal(terminal, BASE)
                np.testing.assert_array_equal(taken, 0)
            chosen = select_fixed(model['fixed'], states, loss, price)
            self.assertEqual(chosen, 6 if price < 64 else 0)
            _, count = decide(model['fixed'], states, fixed=chosen)
            np.testing.assert_array_equal(count, chosen)

    def test_sparse_pooling_by_primary_action_and_vote_count(self):
        ids = np.repeat([0, 1, 8, 40], [96, 32, 1, 32])
        costs = np.full((len(ids), 4), 100)
        costs[ids == 0, OLD] = 0
        costs[ids == 1, INVERT] = 0
        costs[ids == 8, BASE] = 0
        costs[ids == 40, INVERT] = 0
        choices = _choices(ids, costs)
        self.assertEqual(choices[8], OLD)     # sparse cell, pooled count zero
        self.assertEqual(choices[9], INVERT)  # unseen cell, pooled count one
        self.assertEqual(choices[10], OLD)    # unseen count, fall back to action
        self.assertEqual(choices[42], INVERT)
        self.assertEqual(choices[80], BASE)   # entirely unseen action

    def test_ties_prefer_primary_and_shortest_budget(self):
        states = np.zeros((64, 8), dtype=np.int32)
        loss = np.full((64, 4), 352)
        model = fit(states, loss, 0)
        np.testing.assert_array_equal(model['adaptive'], BASE)
        self.assertEqual(select_fixed(model['fixed'], states, loss, 0), 0)
        with self.assertRaises(ValueError):
            decide(np.full_like(model['adaptive'], ASK), states)
        with self.assertRaises(ValueError):
            decide(model['fixed'], states, fixed=8)
        with self.assertRaises(ValueError):
            fit(states, loss, -1)


if __name__ == '__main__':
    unittest.main()
