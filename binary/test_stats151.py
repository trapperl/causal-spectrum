"""Fixed examples and an independent allocation check for the blind 151 test."""

from itertools import combinations, product
import json
from random import Random
import unittest

from binary import stats151 as stats


def session():
    cards = [dict(source=key, animal=y, judge=-1, near=False, secret_id="private")
             for y in range(10) for key in ["original"]*4+["human"]*3+["map"]*3]
    return cards, [-1]*100


class StatsTest(unittest.TestCase):
    def test_abstentions_and_no_named_denominator(self):
        cards, answers = session()
        data = stats.summarize(cards, answers)
        self.assertNotIn("private", json.dumps(data, allow_nan=False))
        self.assertEqual(data["primary"], dict(gap_pp=0, p=1, detectable=False, decision="inconclusive"))
        row = data["by_source"]["original"]
        self.assertEqual((row["cards"], row["owner"]["abstentions"]), (40, 40))
        self.assertEqual(row["owner"]["wilson95"][0], 0)
        self.assertAlmostEqual(row["owner"]["wilson95"][1], 0.0876216, places=6)
        self.assertEqual(row["agreement"]["rate"], 1)
        self.assertIsNone(row["agreement"]["rate_named"])
        self.assertEqual(data["overall"]["agreement"]["neither_correct"], 100)

    def test_one_success_within_one_animal(self):
        cards, answers = session()
        answers[4] = 0
        r = stats.summarize(cards, answers)["primary"]
        self.assertEqual(r["p"], 3/7)
        self.assertEqual(r["gap_pp"], -100/30)
        answers[0], answers[4] = 0, -1
        # A human-only success gives a larger absolute gap than a model-only one.
        self.assertEqual(stats.summarize(cards, answers)["primary"]["p"], 1)

    def test_enumerate_assignments_separately_by_animal(self):
        cards, answers = session()
        counts = [(2, 0), (3, 1), (1, 0)]
        for animal, (o, h) in enumerate(counts):
            for index in [*range(o), *range(4, 4+h)]:
                answers[10*animal+index] = animal
        options = [[sum(slot < 4 for slot in subset) for subset in combinations(range(7), o+h)]
                   for o, h in counts]
        total = sum(o+h for o, h in counts)
        obs = abs(3*sum(o for o, _ in counts)-4*sum(h for _, h in counts))
        gaps = [abs(3*sum(x)-4*(total-sum(x))) for x in product(*options)]
        result = stats.summarize(cards, answers)
        self.assertEqual(result["primary"]["p"], sum(g >= obs for g in gaps)/len(gaps))
        order = Random(151).sample(range(100), 100)
        self.assertEqual(result, stats.summarize([cards[i] for i in order], [answers[i] for i in order]))

    def test_extreme_directions_and_no_secondary_leakage(self):
        cards, _ = session()
        for src in ("human", "original"):
            answers = [c["animal"] if c["source"] == src else -1 for c in cards]
            r = stats.summarize(cards, answers)
            self.assertEqual(r["primary"]["decision"], src+"_higher")
            self.assertEqual(r["primary"]["p"], 1/35**10)
            self.assertTrue(r["primary"]["detectable"])
            self.assertEqual(r["by_source"][src]["owner"]["wilson95"][1], 1)
            for i, c in enumerate(cards):
                if c["source"] == "map":
                    answers[i] = c["animal"]
                c.update(near=True, judge=c["animal"])
            self.assertEqual(stats.summarize(cards, answers)["primary"], r["primary"])

    def test_agreement_directions_and_unchanged_denominators(self):
        cards, answers = session()
        answers[:4] = [0, 0, 1, 2]
        for i, label in enumerate([0, 1, 0, 2]):
            cards[i].update(near=(i == 0), judge=label)
        r = stats.summarize(cards, answers)
        row = r["by_animal"]["bird"]["original"]
        for who in ("owner", "judge"):
            self.assertEqual(row[who]["correct"], 2)
            self.assertEqual(row[who]["clean_correct"], 1)
            self.assertEqual(row[who]["clean_accuracy"], .25)
        self.assertEqual(r["map_minus_original_pp"], -5)
        self.assertEqual(row["near"], 1)
        for k in ("owner_only_correct", "judge_only_correct", "both_correct", "neither_correct"):
            self.assertEqual(row["agreement"][k], 1)
        self.assertEqual(r["overall"]["agreement"]["rate_named"], .5)
        self.assertEqual(r["overall"]["agreement"]["rate"], .98)

    def test_fail_closed(self):
        cards, answers = session()
        for bad in (answers[:-1], answers+[0], tuple(answers), None):
            with self.assertRaises(ValueError):
                stats.summarize(cards, bad)
        for answer in (True, False, None, "-1", -2, 10, 3.0):
            with self.assertRaises(ValueError):
                stats.summarize(cards, [answer]+answers[1:])
        for key, bad in (("animal", -1), ("animal", 1), ("animal", 10), ("animal", False),
                         ("judge", True), ("judge", -2), ("judge", 10), ("source", "human"),
                         ("source", []), ("source", "unknown"), ("near", 1), ("near", None)):
            with self.assertRaises(ValueError):
                stats.summarize([{**cards[0], key: bad}]+cards[1:], answers)
        with self.assertRaises(ValueError):
            stats.summarize([{}]+cards[1:], answers)
        # Same source totals and class totals but wrong per-animal splits.
        cards[0]["source"], cards[14]["source"] = "human", "original"
        with self.assertRaises(ValueError):
            stats.summarize(cards, answers)
