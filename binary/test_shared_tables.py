"""Check the categorical learner with an independent scalar reference and extreme sizes."""
from collections import Counter
from itertools import combinations, islice
import unittest

import numpy as np

import shared_tables as core


def scalar(x, y, groups, nclasses, query):
    prior = Counter(map(int, y))
    result = []
    for item in query:
        scores = [1 + 65536*prior[i]//len(y) for i in range(nclasses)]
        for group in groups:
            counts = Counter(int(t) for row, t in zip(x, y, strict=True)
                             if all(row[k] == item[k] for k in group))
            for i in range(nclasses):
                scores[i] += (65536*counts[i]//(sum(counts.values())+2)) * 2**min(len(group)-1,10)
        result.append(scores)
    return np.asarray(result, dtype=np.int64)


def overflow():
    x = np.zeros((65537, 18), np.uint8)
    y = np.ones(len(x), np.uint8)
    return x, y, list(islice(combinations(range(18), 12), 48)), 2, 10


class Tables(unittest.TestCase):
    def test_scalar(self):
        rng = np.random.default_rng(15158000)
        for alphabet, classes in [(2, 10), (3, 3), (27, 27), (256, 256)]:
            x = rng.integers(0, alphabet, (31, 7), dtype=np.uint8)
            x[3] = alphabet-1
            y = rng.integers(0, classes, len(x), dtype=np.uint8)
            groups = [(1,), (0, 3), (1, 2, 4, 3), tuple(range(7))]
            q = np.vstack([x[:6], 0*x[:1], x[-6:, ::-1]])[::-1]
            model = core.fit(x, y, groups, alphabet, classes)
            np.testing.assert_array_equal(model.scores(q), scalar(x, y, groups, classes, q))
            self.assertEqual(model.describe(),
                             core.fit(x[::-1], y[::-1], groups, alphabet, classes).describe())

    def test_absent_context_and_ties(self):
        x = np.array([[0, 2], [1, 0]])
        y = np.array([0, 1])
        q = np.array([[0, 0], [1, 1], [2, 2]])
        votes = core.fit(x, y, [(0, 1)], 3, 2).scores(q)
        np.testing.assert_array_equal(votes, np.full((3, 2), 32769))
        np.testing.assert_array_equal(votes.argmax(1), np.zeros(3))

    def test_interaction(self):
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 1, 1, 0])
        self.assertTrue((core.fit(x, y, [(0, 1)], 2, 2).scores(x).argmax(1) == y).all())
        self.assertTrue((core.fit(x, y, [(0,), (1,)], 2, 2).scores(x).argmax(1) == 0).all())

    def test_reject_bad_contexts(self):
        x = np.zeros((2, 61), np.uint8)
        y = np.zeros(2, np.int64)
        for g in ([], [()], [(1, 1)], [(61,)], [(-1,)], [(1,), (1,)], [tuple(range(61))]):
            with self.assertRaises(ValueError):
                core.fit(x, y, g, 2, 2)
        model = core.fit(x, y, [tuple(range(60))], 2, 2)
        for bad in (x.astype(float), x+2, x[:0], x[:, 1:]):
            with self.assertRaises(ValueError):
                model.scores(bad)
        with self.assertRaises(ValueError):
            core.fit(x, y-1, [(1,)], 2, 2)

    def test_big_scores_split_batch(self):
        args = overflow()
        a = core.fit(*args).scores(args[0])
        self.assertEqual(a.dtype, np.int64)
        self.assertEqual(a.shape, (65537, 10))
        self.assertTrue((a[:, 1] == 3221192705).all())

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest('No torch')
        if not torch.cuda.is_available():
            self.skipTest('No CUDA')
        x = np.zeros((5, 60), dtype=np.uint8)
        x[1, :], x[2, 0], x[3, -1] = 1, 1, 1
        y = np.array([1, 1, 0, 1, 0])
        for args in [(x, y, [(0,), tuple(range(60))], 2, 2), overflow()]:
            a = core.fit(*args)
            b = core.fit(*args, device='cuda')
            self.assertEqual(a.describe(), b.describe())
            for query in (args[0][::-1], 1-args[0][:5]):
                np.testing.assert_array_equal(a.scores(query), b.scores(query))


if __name__ == '__main__':
    unittest.main()
