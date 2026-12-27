"""Checks for paired scores, equal animal weighting and the 149 decision."""

import json
from math import log2
import unittest

import numpy as np

from binary import score149 as study
from binary.strokes146 import ANIMALS, SCALE


def example(n=4, correct=750_000):
    y = np.zeros((1, 784), np.uint8)
    y[:, ::2] = 1
    mask = np.arange(784)[None, :] < n
    support = np.ones(y.shape, np.int32)
    support[0, :4] = [1, 2, 4, 5]
    p = {k: np.full(y.shape, SCALE//2, np.int32) for k in study.METHODS}
    for k in ("exact", "plain"):
        p[k][mask] = np.where(y[mask], correct, SCALE-correct)
    return p, y, mask, support


class ScoreTest(unittest.TestCase):
    def test_bits_and_groups(self):
        row = study.measure(*example())
        e = row["eligible"]
        self.assertEqual((e["dots"], e["ink"], e["blank"]), (4, 2, 2))
        self.assertEqual([g["dots"] for g in row["support_bins"].values()], [1, 2, 1])
        self.assertAlmostEqual(e["bits_per_dot"]["exact"], -log2(.75))
        self.assertAlmostEqual(e["brier"]["exact"], .25**2)
        for g in row["by_ink"].values():
            self.assertEqual(g["dots"], 2)
            self.assertAlmostEqual(g["gains"]["local"], log2(1.5))
        self.assertAlmostEqual(row["all"]["gains"]["coarse"], log2(1.5)*4/784)

    def test_equal_animal_weight_and_signs(self):
        small = study.measure(*example(1))
        large = study.measure(*example(784, 250_000))
        rows = dict.fromkeys(ANIMALS, small)
        rows[ANIMALS[0]] = large
        result = study.summarize(rows)
        json.dumps(result, allow_nan=False)
        gap = result["eligible"]["gains"]["local"]
        self.assertAlmostEqual(gap["bits_saved"], (9*log2(1.5)-1)/10)
        self.assertEqual((gap["better"], gap["worse"], gap["sign_p"]), (9, 1, 22/1024))
        self.assertEqual(result["eligible"]["gains"]["plain"]["tied"], 10)
        self.assertEqual(result["decision"], "supported")
        # A positive mean alone or nine wins with a negative mean is insufficient.
        rows[ANIMALS[1]] = large
        self.assertFalse(study.summarize(rows)["supported"])
        rows[ANIMALS[1]] = small
        rows[ANIMALS[0]] = study.measure(*example(1, 2_000))
        self.assertFalse(study.summarize(rows)["supported"])
        rows[ANIMALS[0]] = study.measure(*example(1, 500_000))
        self.assertEqual(study.summarize(rows)["eligible"]["gains"]["local"]["sign_p"], 2/512)

    def test_plain_beats_matched_but_loses_to_full_coarse(self):
        p, y, eligible, support = example(1)
        p["plain"][0, 0] = 550_000
        p["coarse"][0, 0] = 650_000
        row = study.measure(p, y, eligible, support)
        result = study.summarize(dict.fromkeys(ANIMALS, row))
        self.assertTrue(result["supported"])
        self.assertEqual(set(result["eligible"]["gains"]),
                         {"local", "coarse", "plain", "matched", "half"})
        gains = result["eligible"]["plain_gains"]
        self.assertAlmostEqual(gains["matched"]["bits_saved"], log2(55/50))
        self.assertAlmostEqual(gains["coarse"]["bits_saved"], log2(55/65))
        self.assertEqual(gains["matched"]["better"], 10)
        self.assertEqual(gains["coarse"]["worse"], 10)
        self.assertEqual(gains["coarse"]["sign_p"], 2/1024)
        self.assertFalse(gains["coarse"]["supported"])

    def test_both_primary_controls_required(self):
        for key in ("local", "coarse"):
            p, y, eligible, support = example()
            p[key] = p["exact"]
            row = study.measure(p, y, eligible, support)
            result = study.summarize(dict.fromkeys(ANIMALS, row))
            self.assertEqual(result["decision"], "inconclusive")
            self.assertEqual(result["eligible"]["gains"][key]["sign_p"], 1)

    def test_missing_or_empty_animals(self):
        rows = dict.fromkeys(ANIMALS[1:], study.measure(*example()))
        missing = study.summarize(rows)
        self.assertEqual(missing["missing_animals"], ANIMALS[:1])
        self.assertFalse(missing["supported"])
        empty = study.measure(*example(0))
        self.assertIsNone(empty["eligible"]["gains"]["local"])
        rows[ANIMALS[0]] = empty
        result = study.summarize(rows)
        self.assertFalse(result["supported"])
        self.assertEqual(result["no_eligible"], ANIMALS[:1])
        no_data = study.summarize(dict.fromkeys(ANIMALS, empty))
        self.assertFalse(no_data["full_coverage"])
        self.assertIsNone(no_data["eligible"]["bits_per_dot"]["exact"])
        self.assertIsNone(no_data["eligible"]["plain_gains"]["matched"]["bits_saved"])
        json.dumps(no_data, allow_nan=False)

    def test_reject_bad_inputs(self):
        p, y, mask, n = example()
        for bad in (mask.astype(int), mask[:, :-1]):
            with self.assertRaises(ValueError):
                study.measure(p, y, bad, n)
        for bad in (0, SCALE, .5):
            with self.assertRaises(ValueError):
                study.measure(dict(p, exact=np.full(y.shape, bad)), y, mask, n)
        with self.assertRaises(ValueError):
            study.measure(p, y, mask, 0*n)
        p["half"][0, -1] += 1
        with self.assertRaisesRegex(ValueError, "outside"):
            study.measure(p, y, mask, n)
        del p["half"]
        with self.assertRaises(ValueError):
            study.measure(p, y, mask, n)


if __name__ == "__main__":
    unittest.main()
