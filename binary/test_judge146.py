"""Offline checks for the held-out Jaccard judge."""

from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from binary import judge146 as study


class JudgeTest(unittest.TestCase):
    def test_cutoff_and_class_ties_are_order_independent(self):
        x = np.zeros((19, 28, 28), dtype=np.uint8)
        x[:, 0, 0] = 1
        x[14:, 0, 1] = 1
        # Fourteen exact matches split seven each. Five more share one vote.
        y = np.array([1, 7]*7 + [1, 1, 7, 7, 7])
        for order in (np.arange(19), np.random.default_rng(9).permutation(19)):
            judge = study.InkJudge(x[order], y[order])
            np.testing.assert_array_equal(judge.predict(x[:1]), [7])
            renamed = study.InkJudge(x[order], 9-y[order])
            np.testing.assert_array_equal(renamed.predict(x[:1]), [2])
        tied = study.InkJudge(x[:-1], y[:-1])
        np.testing.assert_array_equal(tied.predict(x[:1]), [-1])

    def test_blanks_disjoint_and_bad_inputs(self):
        x = np.zeros((16, 28, 28), dtype=np.int32)
        x[1:, 27, 27] = 1
        judge = study.InkJudge(x, np.full(16, 5))
        self.assertEqual(judge.predict(x[:0]).shape, (0,))
        x[2, 27, 27], x[2, 0, 0] = 0, 1
        np.testing.assert_array_equal(judge.predict(x[:3]), [-1, 5, -1])
        for bad in (x*2, -x, x.reshape(16, 784)):
            with self.assertRaises(ValueError):
                judge.predict(bad)
        with self.assertRaises(ValueError):
            study.InkJudge(x[:14], np.arange(14) % 10)

    def test_scalar_fraction_reference_and_batch_boundary(self):
        rng = np.random.default_rng(14)
        x = rng.random((40, 28, 28)) < .17
        y = rng.permutation(40) % 10
        test = rng.random((study.BATCH+1, 28, 28)) < .23
        expected = []
        for row in test:
            scores = [Fraction(int((row & z).sum()), int((row | z).sum())) for z in x]
            cut = sorted(scores, reverse=True)[14]
            fraction = Fraction(15-sum(s > cut for s in scores), scores.count(cut))
            votes = [Fraction(0)]*10
            for label, s in zip(y, scores, strict=True):
                votes[label] += fraction if s == cut else int(s > cut)
            best = max(votes)
            expected.append(votes.index(best) if votes.count(best) == 1 else -1)
        self.assertTrue(any(i >= 0 for i in expected))
        np.testing.assert_array_equal(study.InkJudge(x, y).predict(test), expected)

    def test_balanced_reference_slices(self):
        rng = np.random.default_rng(146)
        data = rng.integers(256, size=(76000, 1), dtype=np.uint8)
        source = np.broadcast_to(data, (len(data), 784))
        for smoke, first, stop in [(True, 1040, 1072), (False, 71656, 75752)]:
            with patch.object(np, "load", return_value=source):
                judge = study.make_judge(".", smoke=smoke)
            count = stop-first
            np.testing.assert_array_equal(judge.votes.sum(axis=0), np.full(10, count))
            for i in range(10):
                order = np.random.default_rng(i).permutation(len(data))
                ink = (data[order[first:stop], 0] >= 100)*784
                rows = slice(i*count, (i+1)*count)
                np.testing.assert_array_equal(judge.ink[rows], ink)
                self.assertTrue(np.all(judge.votes[rows, i] == 1))


if __name__ == "__main__":
    unittest.main()
