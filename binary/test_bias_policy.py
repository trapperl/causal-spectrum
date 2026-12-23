"""Boundary checks on the trust learner and paired error attribution."""
from itertools import product
import unittest

import numpy as np

from bias_bench import score, exact
from bias_policy import (READ, KEEP, REVERSE, _evidence, costs, fit, decide, predict,
                         rolling, fit_exception, exception_actions)


class BiasPolicyTests(unittest.TestCase):
    def test_scoring_matches_individual_reports_and_ignores_padding(self):
        rows = np.array(list(product(range(2), repeat=4)) + [(1, 1, 1, 0)], dtype=np.int8)
        p, r = rows[:, 0], rows[:, 1:]
        valid, evidence = _evidence(p, r)
        self.assertEqual(valid.bit_count(), 17)
        self.assertEqual(costs(valid, evidence),
                         (int((r != np.roll(r, 1, axis=1)).sum()),
                          int((p[:, None] != r).sum()), int((p[:, None] == r).sum())))
        self.assertEqual(costs(0, evidence), (0, 0, 0))

    def test_three_actions_and_scrambled_inputs(self):
        x = np.tile(np.array(list(product(range(2), repeat=4))), (16, 1))
        p = x[:, 0].copy()
        # The second and fourth columns determine whether the rule holds,
        # reverses, or has no relation to an alternating fresh bit.
        code = 2*x[:, 1] + x[:, 3]
        y = np.where(code == 3, np.repeat([0, 1], len(p)//2), p ^ (code == 1))
        r = np.repeat(y[:, None], 3, axis=1)
        r[::3, 0] ^= 1  # A minority of readings conflict with the correct rule.
        model = fit(x, p, r)
        self.assertEqual(model['keys'], [1, 3])
        self.assertEqual(model['actions'], [KEEP, REVERSE, KEEP, READ])
        a = decide(model, x)
        np.testing.assert_array_equal(predict(a, p, r), y)
        self.assertNotIn(REVERSE, fit(x, p, r, inverse=False)['actions'])
        self.assertEqual(fit(x, p, r, width=0)['keys'], [])
        self.assertEqual(model, fit(x, 1-p, 1-r))
        self.assertEqual(model, fit(x, p, r[:, ::-1]))

    def test_rolling_has_no_current_or_future_feedback(self):
        rng = np.random.default_rng(1)
        x = rng.integers(2, size=(192, 8))
        p = rng.integers(2, size=192)
        r = np.repeat(p[:, None], 3, axis=1)
        # With unanimous correct reports READ and KEEP tie, so READ wins.
        self.assertEqual(fit(x, p, r)['actions'], [READ])
        r[::3, 0] ^= 1
        baseline = rolling(x, p, r, 64, block=32, window=32)
        np.testing.assert_array_equal(baseline, KEEP)
        r[96:] ^= 1
        after = rolling(x, p, r, 64, block=32, window=32)
        np.testing.assert_array_equal(after[:64], KEEP)
        np.testing.assert_array_equal(after[64:], REVERSE)

    def test_count_harm_and_help_separately(self):
        p = np.zeros(4, dtype=np.int8)
        r = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1], [0, 0, 0]])
        y = np.array([1, 0, 0, 0])
        m = score(y, p, r, np.array([REVERSE, READ, KEEP, KEEP]))
        self.assertEqual((m['hurt'], m['helped'], m['fixed_hurt'], m['lost_help']), (1, 1, 1, 1))
        self.assertEqual((m['fixed'], m['spoiled']), (2, 1))
        self.assertEqual(m['correct'], m['anchor'] + m['fixed'] - m['spoiled'])

    def test_single_exception_search_and_global_exactness(self):
        z = np.tile(list(product(range(3), repeat=3)), (20, 1))
        p = np.zeros(len(z), dtype=np.int8)
        y = (z[:, 0] == 1) & (z[:, 1] == 0)
        r = np.repeat(y[:, None], 3, axis=1)
        r[::2, 0] ^= True
        m = fit_exception(z, p, r)
        self.assertEqual(m['ending'], [1, 0])
        np.testing.assert_array_equal(predict(exception_actions(m, z), p, r), y)
        zero = dict(next=[[0]*3], out=[0])
        ends_ab = dict(next=[[1, 0, 0], [1, 2, 0], [1, 0, 0]], out=[0, 0, 1])
        self.assertTrue(exact(zero, m, ends_ab))
        self.assertFalse(exact(zero, dict(m, action=READ), ends_ab))
        self.assertFalse(exact(zero, m, zero))
        self.assertEqual(fit_exception(z[:4], p[:4], 1-r[:4])['action'], KEEP)

    def test_invalid_observations(self):
        x = np.ones((10, 8), dtype=int)
        p = np.zeros(10, dtype=int)
        with self.assertRaises(ValueError):
            fit(x, p, x[:, :2])
        with self.assertRaises(ValueError):
            fit(x, p, 2*x[:, :3])
        with self.assertRaises(ValueError):
            fit_exception(3*x, p, x[:, :3])


if __name__ == '__main__':
    unittest.main()
