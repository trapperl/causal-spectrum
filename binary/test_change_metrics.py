"""Check history attribution, present-state accuracy and abstention."""
import json
from itertools import product
import unittest

import numpy as np

if __package__:
    from .change_metrics import merge, score
else:
    from change_metrics import merge, score


class ChangeMetricTests(unittest.TestCase):
    def test_each_prediction_for_each_history(self):
        # Entries indicate agreement with the provisional guess, before and after.
        states = [(True, True), (True, False), (False, False), (False, True)]
        for actual, choice in product(range(4), range(-1, 4)):
            with self.subTest(actual=actual, choice=choice):
                result = score([actual], [choice])
                matrix = [[0] * 5 for _ in range(4)]
                matrix[actual][4 if choice == -1 else choice] = 1
                old, now = states[actual]
                p_old, p_now = states[choice] if choice != -1 else (None, None)
                self.assertEqual(result, dict(
                    n=1, correct=int(actual == choice),
                    wrong=int(choice not in (-1, actual)), withheld=int(choice == -1),
                    past_correct=int(old == p_old), present_correct=int(now == p_now),
                    change_correct=int(choice != -1 and (old != now) == (p_old != p_now)),
                    matrix=matrix))

    def test_merge_matches_full_score_and_preserves_input(self):
        truth = np.array([0, 2, 3, 1, 1, 0, 3], dtype=np.uint64)
        chosen = np.array([-1, 1, 3, 2, 0, 0, -1], dtype=np.int64)
        original = chosen.copy()
        total = {}
        row = score(truth[:3], chosen[:3])
        self.assertIs(merge(total, row), total)
        total['matrix'][2][1] = 9
        self.assertEqual(row['matrix'][2][1], 1)
        total['matrix'][2][1] = 1
        merge(total, score(truth[3:], chosen[3:]))
        merge(total, score([], []))
        self.assertEqual(total, score(truth, chosen))
        self.assertEqual(json.loads(json.dumps(total)), total)
        np.testing.assert_array_equal(chosen, original)

    def test_invalid_inputs(self):
        for truth, choice in ((0, 0), ([1], []), ([[1]], [[1]]), ([0.5], [0]),
                              ([1], [True]), ([-1], [0]), ([4], [0]), ([0], [-2]),
                              ([0], [4]), ([0], [0.0])):
            with self.subTest(truth=truth, choice=choice), self.assertRaises(ValueError):
                score(truth, choice)

    def test_invalid_merge_does_not_mutate_total(self):
        total = score([2], [1])
        row = score([0], [-1])
        for bad in ({}, dict(row, matrix=[[1]]), dict(row, n=42), dict(row, extra=1)):
            with self.assertRaises(ValueError):
                merge(total, bad)
            self.assertEqual(total, score([2], [1]))


if __name__ == '__main__':
    unittest.main()
