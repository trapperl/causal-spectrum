"""Synthetic arithmetic and accounting checks. No generated experiment trials."""

from fractions import Fraction as F
from types import SimpleNamespace as Row
import json
import unittest

import score


def summaries():
    # Directly build illustrative aggregates to exercise threshold boundaries.
    worlds = []
    for i in range(16):
        arms = {}
        for a in score.ARMS:
            acc = F(17, 20)
            loss = F(1, 2)
            if a == "full":
                acc, loss = F(19, 20), F(499, 1000)
            if a == "unmerged":
                acc = F(96, 100)
            if a in ("cut1", "cut2"):
                acc = F(9, 10)
            arms[a] = {s: dict(accuracy=score.ratio(acc), brier=score.ratio(loss),
                               hits=90, n=96, ties=0, traced=81) for s in score.SCOPES}
        pairs = {c: dict(n=40, both={a: 36 for a in score.ARMS}) for c in score.CHANNELS}
        worlds.append(dict(arms=arms, output=score.CHANNELS[i % 3], pairs=pairs))
    return worlds


class Scores(unittest.TestCase):
    def test_grid_and_ties(self):
        q = [0] * 256
        q[10] = q[44] = score.L // 2
        self.assertEqual(score._score_byte(q, 10, 5), (False, True, False, score.L ** 2 // 2))
        q[10] -= 1
        with self.assertRaises(ValueError):
            score._score_byte(q, 44, 3)
        q[0] = 1
        self.assertEqual(score._score_byte(q, 44, 3),
                         (True, False, True, sum((p - (j == 44) * score.L) ** 2
                                                 for j, p in enumerate(q))))
        self.assertFalse(score._score_byte(q, 44, 2)[2])
        self.assertFalse(score._score_byte(q, 10, 3)[0])
        q[0] = -1
        q[10] += 2
        with self.assertRaises(ValueError):
            score._score_byte(q, 10, 1)

    def test_balance_and_nonbinary_winner(self):
        test = [Row(action=7, answer=k) for k in [2, 2, 2, 4]]
        q = [0] * 256
        q[2] = score.L
        outcomes = [score._score_byte(q, t.answer, 3) for t in test]
        stats = score._stats(test, outcomes, range(4))
        self.assertEqual(stats["hits"], 3)
        self.assertEqual(stats["accuracy"], [1, 2])
        self.assertEqual(stats["brier"], [1, 2])
        # The right byte beats the other nominal spelling but loses to byte 30.
        q[2], q[30] = 1, score.L - 1
        self.assertFalse(score._score_byte(q, 2, 3)[0])

    def test_matched_changes(self):
        test = [Row(cue=bytes([t, 0, i, 0, 0, 0, s, 0, 0, 0]), answer=y)
                for t, i, s, y in [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1),
                                   (0, 0, 1, 1), (1, 1, 1, 0), (2, 0, 0, 0)]]
        self.assertEqual(score._pairs(test, range(6)),
                         dict(text=[(0, 1), (1, 5)], image=[(0, 2)], sound=[(0, 3)]))

    def test_thresholds_and_output(self):
        worlds = summaries()
        result = score._evaluate(worlds)
        self.assertTrue(all(result["gates"].values()))
        encoded = json.dumps(result)
        self.assertLess(len(encoded), 800000)
        self.assertLess(len(score.report(json.loads(encoded)).encode()), 60000)
        self.assertEqual(score._fmt([-1, 20000]), "-0.01")
        worlds[1]["arms"]["cut2"]["novel"]["accuracy"] = [901, 1000]
        worlds[2]["pairs"]["text"]["both"]["full"] = 35
        worlds[3]["arms"]["direct"]["novel"]["brier"] = [4999, 10000]
        worlds[4]["arms"]["unmerged"]["novel"]["accuracy"] = [961, 1000]
        changed = score._evaluate(worlds)["gates"]
        self.assertEqual(changed, dict(compounding=False, channels=False,
                                       pair_coverage=True, walk_numeric=False, merge_accuracy=False))

    def test_coverage_and_dependencies(self):
        worlds = summaries()
        worlds[0]["arms"]["full"]["novel"]["traced"] -= 1
        worlds[0]["pairs"]["image"] = dict(n=31, both={a: 31 for a in score.ARMS})
        gates = score._evaluate(worlds)["gates"]
        self.assertFalse(gates["channels"])
        self.assertFalse(gates["pair_coverage"])
        self.assertFalse(gates["compounding"])
        with self.assertRaises(ValueError):
            score.aggregate([])
        with self.assertRaises(ValueError):
            score._check_panel([])


if __name__ == "__main__":
    unittest.main()
