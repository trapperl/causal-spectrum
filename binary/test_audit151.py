"""Check 151's overlap controls, paired recognition and separation of stages."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from binary import audit151 as study
from binary.judge146 import InkJudge


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((3, 10, 2, 28, 28), np.uint8)
        self.humans = np.zeros((10, 3, 28, 28), np.uint8)
        self.train = np.zeros((10, 4, 28, 28), np.uint8)
        self.unused = np.zeros((10, 2, 28, 28), np.uint8)
        # Disjoint ink locations, with two unambiguous votes per label.
        refs = np.zeros((10, 28, 28), np.uint8)
        refs[np.arange(10), np.arange(10)*2+2, 3] = 1
        self.judge = InkJudge(np.repeat(refs, 2, axis=0), np.repeat(np.arange(10), 2))
        self.images[0, :, 0] = refs
        self.images[1, :, 1] = refs
        self.images[2, :, 0] = np.roll(refs, 1, axis=0)
        self.humans[:, 0] = refs
        self.humans[:, 1] = np.roll(refs, 1, axis=2)
        self.train[:5, 0] = refs[:5]
        self.train[5:, 3] = refs[5:]
        self.unused[:, 1] = refs

    def extract(self):
        return study.extract(self.images, self.humans, self.train, self.unused, self.judge)

    def test_private_extraction_and_shifted_matches(self):
        with patch.object(study, "_aggregate", side_effect=AssertionError):
            private = self.extract()
        self.assertNotIn("sources", private)
        data, labels, near = study.report(json.loads(json.dumps(private, allow_nan=False)))
        json.dumps(data, allow_nan=False)
        self.assertEqual((data["train_per_animal"], data["matched_bank_per_animal"]), (4, 2))
        human = data["sources"]["human"]
        self.assertEqual((human["attempts"], human["right"], human["rejected"]), (30, 10, 20))
        self.assertEqual((human["near_hits"], human["penalized_right"]), (10, 0))
        self.assertEqual(human["training"]["near_50"], 20)
        self.assertEqual(human["training"]["exact"], 20)  # 10 blanks and 10 unshifted
        self.assertEqual(human["unused"]["near_50"], 20)
        self.assertEqual(human["half_1"]["near_50"], 10)
        self.assertEqual(human["half_2"]["near_50"], 10)
        self.assertAlmostEqual(human["matched_training"]["mean_shifted"], 1/3)
        self.assertAlmostEqual(human["matched_training"]["rate_50"], 1/3)
        self.assertAlmostEqual(human["training"]["mean_shifted"], 2/3)
        np.testing.assert_array_equal(labels["original"][:, 0], np.arange(10))
        np.testing.assert_array_equal(labels["misaligned"][:, 0], np.roll(np.arange(10), 1))
        np.testing.assert_array_equal(near["human"], np.tile([True, True, False], (10, 1)))
        self.assertFalse(near["misaligned"].any())
        for mode in study.SOURCES:
            for field in ("right", "rejected", "penalized_right", "attempts"):
                self.assertEqual(data["sources"][mode][field],
                                 sum(r["sources"][mode][field] for r in data["by_animal"].values()))

    def test_paired_differences_and_denominators(self):
        data, _, _ = study.report(self.extract())
        versus = data["paired"]["map_vs_original"]
        self.assertEqual((versus["raw"]["gained"], versus["raw"]["lost"]), (10, 10))
        self.assertEqual((versus["penalized"]["gained"], versus["penalized"]["lost"]), (0, 0))
        other = data["paired"]["map_vs_misaligned"]
        self.assertEqual(other["raw"]["net"], 10)
        self.assertEqual(other["raw"]["animals_better"], 10)
        self.assertEqual(other["raw"]["animal_sign_p"], 2/1024)
        self.assertEqual(data["sources"]["map"]["attempts"], 20)
        self.assertEqual(data["sources"]["map"]["penalized_right"], 0)
        self.assertEqual(data["sources"]["misaligned"]["right"], 0)

    def test_exact_cutoffs(self):
        queries = np.zeros((4, 28, 28), np.uint8)
        bank = np.zeros((1, 28, 28), np.uint8)
        bank[:, 0, :10] = 1
        for row, amount in zip(queries, (4, 5, 6, 8)):
            row[1, :amount] = 1
        overlaps, literal = study._screen(queries, bank)
        result = study._bank(overlaps, literal)
        self.assertEqual([result[f"near_{p}"] for p in (50, 60, 80)], [3, 2, 1])
        self.assertEqual(result["exact"], 0)

    def test_reject_bad_input_and_incomplete_features(self):
        with self.assertRaises(ValueError):
            study.extract(self.images, self.humans, self.train[:, :3], self.unused, self.judge)
        with self.assertRaises(ValueError):
            study.extract(self.images, self.humans[:, :2], self.train, self.unused, self.judge)
        private = self.extract()
        private["overlap"]["map"][0][0][0] = 1_000_001
        with self.assertRaises(ValueError):
            study.report(private)
        private = self.extract()
        private["labels"]["original"].pop()
        with self.assertRaises(ValueError):
            study.report(private)


if __name__ == "__main__":
    unittest.main()
