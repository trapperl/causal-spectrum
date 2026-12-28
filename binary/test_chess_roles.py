"""Scorer fixtures for 156. No chess data or model files."""
from fractions import Fraction
import unittest

from chess_roles import ARMS, balance, combine, decision, display


def sample(rows):
    questions = {}
    for q, row in enumerate(rows):
        # Board-independent control always replies yes, even to rare targets.
        n0, n1 = sum(row[:3]), sum(row[3:])
        questions[q] = {a: row+[0] for a in ARMS}
        questions[q]["blind"] = [0, 0, n0, 0, 0, n1, n0+n1-row[2]-row[5]]
    return {"questions": questions, "missing_keys": dict.fromkeys(ARMS, 0)}


class ScoreTest(unittest.TestCase):
    def test_mark_and_unknown(self):
        self.assertEqual(balance([1, 0, 0, 1, 0, 1]), 50)
        self.assertEqual(balance([0, 1, 0, 0, 0, 4]), 50)
        self.assertEqual(balance([0, 0, 9, 1, 0, 0]), -100)
        self.assertIsNone(balance([3, 0, 0, 0, 0, 0]))

    def test_blind_majority_cannot_win(self):
        # A pooled scorer would give this question-only strategy 98.
        for c in [[99, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 99], [0, 5, 0, 0, 2, 0]]:
            self.assertEqual(balance(c), 0)

    def test_equal_questions_equal_turns(self):
        a = sample([[100, 0, 0, 0, 0, 100], [0, 0, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0]])
        b = sample([[1, 0, 0, 0, 0, 1]])
        score = combine({"white": a, "black": b})
        self.assertEqual(score["white"]["excluded"], {2: [1, 0]})
        self.assertEqual(score["white"]["R2_better_equal_worse"]["blind"], [1, 0, 1])
        self.assertEqual(score["equal_turns"]["R2"], "50.000")
        self.assertEqual(score["equal_turns"]["blind"], "0.000")
        self.assertEqual(score["without_best"]["scores"]["R2"], "0.000")
        self.assertFalse(score["meets_rule"])

    def test_invalid_and_inconclusive(self):
        a = sample([[1, 0, 0, 0, 0, 0]])
        b = sample([[1, 0, 0, 0, 0, 1]])
        self.assertIsNone(combine({"white": a, "black": b})["meets_rule"])
        b["questions"][0]["blind"] = [1, 0, 0, 0, 0, 1, 0]
        with self.assertRaisesRegex(ValueError, "blind"):
            combine({"white": a, "black": b})
        b["questions"][0]["blind"] = [0]*7
        with self.assertRaisesRegex(ValueError, "unequal masks"):
            combine({"white": a, "black": b})

    def test_exact_pass_boundary(self):
        x = dict.fromkeys(ARMS, Fraction())
        x["R2_vote"] = 100  # diagnostic only
        x["R2"] = 1
        self.assertTrue(decision(x))
        x["flat_vote"] = Fraction(1, 1000000)
        self.assertFalse(decision(x))
        x["R2"] = Fraction(999999, 1000000)
        self.assertEqual(display(x["R2"]), "1.000")
        self.assertFalse(decision(x))


if __name__ == "__main__":
    unittest.main()
