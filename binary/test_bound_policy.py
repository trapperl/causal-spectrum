"""Test information boundaries, price accounting, and learned actions."""
import unittest

import numpy as np

from bound_policy import (ASK, DEFER, HORIZON, NEW, OLD, decide, features,
                          first_unique, fit, fixed_budget, score)


class PolicyTests(unittest.TestCase):
    def test_backward_induction_and_no_hindsight(self):
        # Half will need a different recipe. Until step 2 the histories
        # are indistinguishable, then the observed state tells which to use.
        states = np.zeros((40,9), int)
        states[20:,2:] = 3
        wrong = np.zeros((40,9,2), bool)
        wrong[:20,:,NEW] = True
        wrong[20:,:,OLD] = True
        adaptive, fixed = fit(states, wrong)
        self.assertTrue((adaptive[:2,0] == ASK).all())
        action, t = decide(adaptive, states)
        np.testing.assert_array_equal(t, 2)
        np.testing.assert_array_equal(action, np.arange(40)>=20)
        self.assertEqual(fixed_budget(fixed, states, wrong), 2)
        self.assertTrue((decide(fixed, states, 0)[0] == DEFER).all())
        # An earlier stage may not pick the best future answer in hindsight.
        hidden = np.zeros_like(states)
        always, _ = fit(hidden, wrong)
        np.testing.assert_array_equal(decide(always, hidden)[0], DEFER)
        np.testing.assert_array_equal(decide(always, hidden)[1], 0)
        self.assertTrue((adaptive[-1] != ASK).all())

    def test_terminal_stopping_and_costs(self):
        states = np.zeros((3,9), int)
        states[1:,1:] = 3
        wrong = np.ones((3,9,2),bool)
        wrong[0,:,OLD] = False
        loss = score(np.array([OLD,NEW,DEFER]), np.array([0,1,8]), wrong)
        np.testing.assert_array_equal(loss, [0,101,38])
        p = np.full((HORIZON+1,6), DEFER, int)
        states[2,0] = 3
        p[0,3] = ASK
        p[1,3] = OLD
        states[:,2:] = 999  # never inspected after a decision
        a,t = decide(p, states)
        np.testing.assert_array_equal(a, [DEFER,DEFER,OLD])
        np.testing.assert_array_equal(t, [0,0,1])
        with self.assertRaises(ValueError):
            decide(p, states, 9)

    def test_missing_context_abstains_and_features_ignore_recipe_ids(self):
        a = np.zeros((3,9,2,4), int)
        a[...,2] = 1
        a[...,3] = 3
        a[0,:,1,1] = 2
        split = np.zeros((3,9), int)
        split[1] = 1
        states = features(a,split)
        self.assertEqual(len(set(states[:,0])), 3)
        a[...,0] += np.arange(2)*200 + 15
        np.testing.assert_array_equal(states, features(a,split))
        learned,_ = fit(states[:1], np.zeros((1,9,2), bool))
        np.testing.assert_array_equal(decide(learned,states[1:])[0], DEFER)

    def test_unique_means_one_exact_behavior_across_both_tiers(self):
        s = np.zeros((4,9,2,4), int)
        s[...,2] = 1
        s[0,2:,0,1] = 1
        s[1,:,1,1] = 1
        s[2,:,:,1] = 1
        a,t = first_unique(s)
        np.testing.assert_array_equal(a, [NEW,OLD,DEFER,DEFER])
        np.testing.assert_array_equal(t, [2,0,0,8])


if __name__ == '__main__':
    unittest.main()
