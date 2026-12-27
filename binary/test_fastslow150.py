"""Pipeline checks for the drawing study, with synthetic inputs only."""

from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

from binary import fastslow150 as study


class RunnerTest(unittest.TestCase):
    def test_disjoint_row_ids_and_ink_threshold(self):
        for smoke, start, middle, stop in ((True, 1400, 1656, 1912), (False, 78148, 80196, 82244)):
            x = np.full((max(stop, 1072), 784), 99, np.uint8)
            x[:, :17] += ((np.arange(len(x))[:, None] >> np.arange(17)) & 1).astype(np.uint8)
            with patch.object(np, "load", return_value=x):
                banks = study.load(Path("."), smoke)
            self.assertEqual(banks.shape, (2, (middle-start)//128, 10, 128, 28, 28))
            for i in range(10):
                pages = banks[:, :, i].reshape(stop-start, 784)
                ids = pages[:, :17] @ (1 << np.arange(17))
                order = np.random.default_rng(i).permutation(len(x))
                np.testing.assert_array_equal(ids, order[start:stop])
                self.assertFalse(pages[:, 17:].any())
            with patch.object(np, "load", return_value=x[:-1]), self.assertRaises(ValueError):
                study.load(Path("."), smoke)

    def test_local_drift_stops_generation(self):
        data = np.zeros((2, 10, 128, 28, 28), np.uint8)
        wrong = np.full((4, 6, 28, 28), 2, np.uint8)
        with patch.object(study.s, "draw", return_value=wrong), self.assertRaisesRegex(RuntimeError, "146"):
            study.generate(data, study.settings(True))

    def test_decision_needs_all_primary_comparisons(self):
        hits = np.zeros((16, 10, 6, 80), bool)
        hits[:, :, -1, 1] = True
        flags = np.zeros_like(hits)
        def decide():
            return study.verdict(study.score150.summarize(hits, flags))
        self.assertTrue(decide())
        for mode in range(5):
            hits[:, :, mode, 1] = True
            self.assertFalse(decide())
            hits[:, :, mode, 1] = False
        flags[:, :, -1, 1] = True
        self.assertFalse(decide())
        with self.assertRaises(ValueError):
            study.verdict(study.score150.summarize(hits[:2], flags[:2]))

    def test_fixed_denominator_after_judge_rejection_and_copy_flag(self):
        pages = np.zeros((1, 10, 6, 2, 28, 28), np.uint8)
        train = np.zeros((1, 10, 128, 28, 28), np.uint8)
        unused = train.copy()
        train[0, :, 1, 0, 0] = pages[0, :, -1, 1, 0, 0] = 1
        class Judge:
            def predict(self, x):
                labels = np.full((10, 6, 2), -1, np.int64)
                labels[:, -1, 1] = np.arange(10)
                return labels.ravel()
        scores, audit, rejected = study.evaluate(pages, train, unused, Judge())
        self.assertEqual(scores["attempts_per_method"], 20)
        self.assertEqual(scores["raw"]["right"]["map"], 10)
        self.assertEqual(scores["clean"]["right"]["map"], 0)
        self.assertEqual(rejected["map"], 10)
        self.assertEqual(audit["map"]["train_50"], 10)
