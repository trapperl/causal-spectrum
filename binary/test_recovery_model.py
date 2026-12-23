"""Small deterministic examples of learning and applying memory checks."""
from itertools import product
import unittest

import numpy as np

from recovery_model import calibrate, codes, fit_checks, run, votes


# First group remembers a symbol and its inverse. Second group counts toggles.
MODEL = dict(channels=2, groups=[[[0, 10, 0], [0, 5, 1]], [[1, 6, 0]]])
PARITY, LEFT, RIGHT = [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]
POLICY = dict(tables=[PARITY, LEFT, RIGHT], threshold=2)


class RecoveryModelTests(unittest.TestCase):
    def test_all_two_bit_vote_tables(self):
        tables = list(product((-1, 0, 1), repeat=4))
        delta = votes(tables, 2)
        for i, table in enumerate(tables):
            for bit, state, group in product(range(2), range(4), range(2)):
                now, edited = table[state], table[state ^ (1 << group)]
                expected = 0 if -1 in (now, edited) else int(edited == bit) - int(now == bit)
                self.assertEqual(delta[i, bit, state, group], expected)

    def test_tie_resolved_then_edit_persists(self):
        initial = np.ones((2, 1, 2), np.uint8)
        events = np.zeros((2, 5, 2), np.uint8)
        events[:, 4, 1] = 2
        sensors = np.array([[0, 0, 1, 1, 2], [0, 0, 2, 2, 2]])
        bits = np.array([[1, 1, 1, 0, 1], [1, 1, 1, 0, 0]])
        trace, actions, peaks = run(MODEL, POLICY, initial, events, sensors, bits)
        # Two parity contradictions leave a tie. The third reading chooses
        # which group to edit. One countervote cannot undo the correction.
        np.testing.assert_array_equal(actions, [[-1,-1,0,-1,-1], [-1,-1,1,-1,-1]])
        np.testing.assert_array_equal(peaks, [3, 3])
        np.testing.assert_array_equal(trace[:, 2], [[1,0,0], [0,1,1]])
        np.testing.assert_array_equal(codes(MODEL, trace), [[0,0,1,1,3], [0,0,2,2,0]])
        for end in range(1, 5):
            x, a, p = run(MODEL, POLICY, initial, events[:, :end],
                          sensors[:, :end], bits[:, :end])
            np.testing.assert_array_equal(x, trace[:, :end])
            np.testing.assert_array_equal(a, actions[:, :end])
            np.testing.assert_array_equal(p, [0, 0] if end < 3 else peaks)

    def test_smallest_threshold_under_clean_budget(self):
        initial = np.ones((4, 1, 2), np.uint8)
        events = np.zeros((4, 3, 2), np.uint8)
        bits = np.array([[0,0,0], [1,0,1], [1,1,0], [1,1,1]])
        sensors = np.ones_like(bits)
        for budget, threshold in [(0, 4), (25, 3), (50, 2), (75, 1)]:
            policy = calibrate(MODEL, POLICY['tables'], initial, events, sensors, bits, budget)
            self.assertEqual(policy['threshold'], threshold)
            self.assertEqual(policy['calibration_edits'], 4 - threshold)
            _, actions, _ = run(MODEL, policy, initial, events, sensors, bits)
            self.assertEqual((actions >= 0).any(1).sum(), 4 - threshold)

    def test_reject_inconsistent_constant_or_missing_readings(self):
        initial = np.array([[[1+a, 1+b]] for a,b in product(range(2), repeat=2)] * 8)
        events = np.zeros((len(initial), 3, 2), np.uint8)
        sensors = np.tile(np.arange(3), (len(initial), 1))
        a, b = initial[:, 0].T - 1
        bits = np.column_stack([a ^ b, a, np.zeros_like(b)])
        bits[len(bits)//2:, 1] ^= 1
        for _ in range(2):
            tables = fit_checks(MODEL, initial, events, sensors, bits, 4)
            self.assertEqual(tables, [PARITY] + [[-1] * 4] * 3)

    def test_refuse_ambiguous_orientation(self):
        with self.assertRaises(ValueError):
            codes(MODEL, np.array([[1, 1, 0]], np.uint8))


if __name__ == '__main__':
    unittest.main()
