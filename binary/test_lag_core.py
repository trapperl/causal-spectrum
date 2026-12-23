"""Independent selector, deployment and parity checks for the mixed byte studies."""
from collections import Counter
import unittest

import numpy as np

import lag_core as core
import shared_tables


def naive(x, y, width, seed):
    order = np.random.default_rng([seed, 9187]).permutation(x.shape[1]).tolist()
    picked = []
    def rate(next_column):
        buckets = {}
        for row, label in zip(x, y, strict=True):
            addr = tuple(row[picked+[next_column]])
            buckets.setdefault(addr, Counter())[int(label)] += 1
        return sum(65536*sum(c*(c-1) for c in counts.values())//(sum(counts.values())+1)
                   for counts in buckets.values())
    for _ in range(width):
        j = max(order, key=rate)
        picked.append(j)
        order.remove(j)
    return tuple(picked)


class Discovery(unittest.TestCase):
    def test_matches_scalar_in_both_counting_paths(self):
        rng = np.random.default_rng(15160312)
        for alphabet in (2, 3, 256):
            x = rng.integers(alphabet, size=(55, 7), dtype=np.uint8)
            x = np.repeat(x, 3, axis=0)
            y = (x[:, 4] ^ (x[:, 1] & 1)).astype(np.uint8)
            selected = core.select(x, y, 5, 173)
            self.assertEqual(selected, naive(x, y, 5, 173))
            # XOR can hide either variable in isolation. Test first-choice
            # recovery separately with an unambiguous marginal signal.
            self.assertEqual(core.select(x, x[:, 4], 1, 173), (4,))

    def test_permutation_ties_no_preference_for_first_lags(self):
        rng = np.random.default_rng(872)
        x = np.zeros((20, 20), dtype=np.uint8)
        y = rng.integers(3, size=len(x), dtype=np.uint8)
        self.assertEqual(core.select(x, y, 4, 271), naive(x, y, 4, 271))
        self.assertNotEqual(core.select(x, y, 4, 271), (0, 1, 2, 3))

    def test_subsampling_and_rejections(self):
        rng = np.random.default_rng(98)
        x = rng.integers(4, size=(8200, 8), dtype=np.uint8)
        y = x[:, -1]
        ids = np.random.default_rng(13).choice(len(x), 8192, replace=False)
        self.assertEqual(core.select(x, y, 3, 13), core.select(x[ids], y[ids], 3, 13))
        for args in [(x, y, 0), (x, y, 9), (x, y[:-1], 1), (x/2, y, 1)]:
            with self.assertRaises(ValueError):
                core.select(*args, 13)

    def test_compact_scores_match_all_256(self):
        rng = np.random.default_rng(342)
        x = rng.integers(3, size=(128, 18), dtype=np.uint8)
        y = np.array([1, 9, 255, 30], dtype=np.uint8)[rng.integers(4, size=len(x))]
        groups = [(17, 0, 3, 2), (4, 3)]
        ref = shared_tables.fit(x, y, groups, 3, 256)
        exp = core.Experiment('cpu')
        small = exp.fit('learned', x, y, groups, 3)
        q = x[::-1].copy()
        q[:, 8] = 0
        scores = ref.scores(q)
        np.testing.assert_array_equal(small.scores(q), scores)
        np.testing.assert_array_equal(small.predict(q), scores.argmax(1))
        self.assertTrue((scores[:, 0] == 1).all())
        self.assertEqual(exp.records['learned']['input_columns'], [0, 2, 3, 4, 17])

    def test_cuda_voting(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable here')
        if not torch.cuda.is_available():
            self.skipTest('CUDA required for scored checks')
        x = np.arange(256, dtype=np.uint8).reshape(32,8)
        groups = [tuple(range(7)), (7,)]
        y = np.where(x[:, 0] < 128, 0, 255).astype(np.uint8)
        cpu = shared_tables.fit(x, y, groups, 256, 256)
        paired = core.Experiment('cuda').fit('learned', x, y, groups, 256)
        for q in (x[::-1], 255-x):
            np.testing.assert_array_equal(paired.scores(q), cpu.scores(q))
            np.testing.assert_array_equal(paired.predict(q), cpu.scores(q).argmax(1))
