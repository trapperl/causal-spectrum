"""Independent checks of the revised-versus-draft test and its denominators."""

from itertools import combinations, product
import json
from math import comb
from random import Random
import unittest

from binary import stats152 as stats


def trial():
    cards = [dict(source=source, animal=y, judge=-1, near=False, private="never export")
             for y in range(10) for source in ["draft"]*7+["surrounding"]*7]
    return cards, [-1]*140


class StatsTest(unittest.TestCase):
    def test_abstentions_and_intervals(self):
        cards, answers = trial()
        data = stats.summarize(cards, answers)
        self.assertNotIn("never export", json.dumps(data, allow_nan=False))
        self.assertEqual(data["primary"], dict(gap_pp=0, p=1, detectable=False, decision="inconclusive"))
        row = data["by_source"]["draft"]
        self.assertEqual(row["cards"], 70)
        self.assertEqual(row["owner"]["abstentions"], 70)
        self.assertEqual(row["owner"]["wilson95"][0], 0)
        self.assertAlmostEqual(row["owner"]["wilson95"][1], .05202306, places=6)
        self.assertIsNone(row["agreement"]["rate_named"])
        self.assertEqual(row["agreement"]["both_abstained"], 70)

    def test_enumerate_two_strata_and_shuffle(self):
        cards, answers = trial()
        # Enumerate whole allocations without calling the count routine.
        counts = [(1, 2), (0, 2)]
        models = []
        for y, (draft, revised) in enumerate(counts):
            for index in [*range(draft), *range(7, 7+revised)]:
                answers[14*y+index] = y
            models.append([sum(1 if pos >= 7 else -1 for pos in allocation)
                           for allocation in combinations(range(14), draft+revised)])
        gap = sum(revised-draft for draft, revised in counts)
        gaps = [sum(item) for item in product(*models)]
        data = stats.summarize(cards, answers)
        self.assertEqual(data["primary"]["gap_pp"], 100*gap/70)
        self.assertEqual(data["primary"]["p"], sum(abs(g) >= abs(gap) for g in gaps)/len(gaps))
        order = Random(152).sample(range(140), 140)
        self.assertEqual(data, stats.summarize([cards[i] for i in order], [answers[i] for i in order]))

    def test_extreme_directions_and_no_secondary_leakage(self):
        for source in ("draft", "surrounding"):
            cards, _ = trial()
            answers = [c["animal"] if c["source"] == source else -1 for c in cards]
            data = stats.summarize(cards, answers)
            primary = data["primary"]
            self.assertEqual(primary["decision"], source+"_higher")
            self.assertEqual(primary["p"], 2/comb(14, 7)**10)
            self.assertEqual(primary["gap_pp"], 100 if source == "surrounding" else -100)
            self.assertTrue(primary["detectable"])
            self.assertEqual(data["by_source"][source]["owner"]["wilson95"][1], 1)
            for card in cards:
                card.update(near=True, judge=card["animal"])
            self.assertEqual(stats.summarize(cards, answers)["primary"], primary)

    def test_near_flags_and_disagreements(self):
        cards, answers = trial()
        answers[:5] = [0, 0, 1, 2, -1]
        for i, label in enumerate([0, 1, 0, 2, 1]):
            cards[i].update(near=i == 0, judge=label)
        data = stats.summarize(cards, answers)
        row = data["by_animal"]["bird"]["draft"]
        for who in ("owner", "judge"):
            self.assertEqual(row[who]["correct"], 2)
            self.assertEqual(row[who]["clean_correct"], 1)
            self.assertEqual(row[who]["clean_accuracy"], 1/7)
            self.assertEqual(data["by_source"]["draft"][who]["clean_accuracy"], 1/70)
        for key in ("both_correct", "owner_only_correct", "judge_only_correct", "judge_only_named"):
            self.assertEqual(row["agreement"][key], 1)
        self.assertEqual(row["agreement"]["same_named"], 2)
        self.assertEqual(row["agreement"]["rate_named"], .5)
        self.assertEqual(row["agreement"]["both_abstained"], 2)
        self.assertEqual(row["agreement"]["same"], 4)

    def test_reject_unbalanced_or_incomplete_sessions(self):
        cards, answers = trial()
        for bad in (answers[:-1], answers+[0], tuple(answers), None):
            with self.assertRaises(ValueError):
                stats.summarize(cards, bad)
        for bad in (True, None, -2, '0', 10, 3.0):
            with self.assertRaises(ValueError):
                stats.summarize(cards, [bad]+answers[1:])
        for field, value in (("animal", -1), ("animal", 2), ("animal", True), ("judge", 11),
                             ("source", "earlier"), ("source", []), ("near", 1)):
            with self.assertRaises(ValueError):
                stats.summarize([{**cards[0], field: value}]+cards[1:], answers)
        cards[0]["source"], cards[21]["source"] = "surrounding", "draft"
        with self.assertRaises(ValueError):
            stats.summarize(cards, answers)
