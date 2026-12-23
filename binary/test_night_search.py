"""Validate prefix search on CPU and optionally on CUDA."""
import unittest
from unittest.mock import patch

import numpy as np

from night_search import search


def brute(table, observed):
    expected = np.empty((len(observed), 8, 3), dtype=np.int32)
    for t in range(8):
        cols = [i for i in range(12*(t+1)) if i % 12 < 8]
        for j, row in enumerate(observed):
            counts = np.count_nonzero(row[cols] != table[:, cols], axis=1)
            expected[j, t] = counts.argmin(), counts.min(), (counts == counts.min()).sum()
    return expected


class NightSearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(88911)
        self.table = rng.integers(2, size=(31, 192), dtype=np.int8)
        self.table[30] = self.table[2]
        self.observed = rng.integers(2, size=(13, 192), dtype=np.int8)
        self.observed[5] = self.table[2]

    def test_matches_hamming_and_keeps_first_tie(self):
        expected = brute(self.table, self.observed)
        for batch, dtype in [(1, bool), (5, np.uint8), (256, np.int8)]:
            actual = search(self.table.astype(dtype), self.observed.astype(dtype), batch=batch)
            for result in actual:
                self.assertEqual(result.dtype, np.int32)
                self.assertEqual(result.shape, (13, 8))
            np.testing.assert_array_equal(np.stack(actual, axis=-1), expected)
            self.assertEqual((actual[0][5, -1], actual[1][5, -1], actual[2][5, -1]), (2, 0, 2))

    def test_all_tie_and_worst_possible_score(self):
        ids, misses, ties = search(np.zeros((257, 96), dtype=np.int8),
                                   np.ones((1, 96), dtype=np.int8))
        np.testing.assert_array_equal(ids, 0)
        np.testing.assert_array_equal(misses[0], np.arange(8, 65, 8))
        np.testing.assert_array_equal(ties, 257)

    def test_heldout_and_future_bits_inaccessible(self):
        expected = search(self.table, self.observed)
        for values in [self.table, self.observed]:
            values[:, 96:] = -1
            for start in range(8, 96, 12):
                values[:, start:start+4] = -1
        np.testing.assert_array_equal(search(self.table, self.observed), expected)
        self.observed[:, 36:44] ^= 1
        self.table[:, 48:56] ^= 1
        later = search(self.table, self.observed)
        for before, after in zip(expected, later):
            np.testing.assert_array_equal(after[:, :3], before[:, :3])
        np.testing.assert_array_equal(np.stack(later, axis=-1), brute(self.table, self.observed))

    def test_invalid_inputs(self):
        for bad in [self.observed[:0], self.observed[:, :95], self.observed[0],
                    self.observed.astype(float), self.observed * 2]:
            with self.assertRaises(ValueError):
                search(self.table, bad)
        with self.assertRaises(ValueError):
            search(self.table, self.observed, batch=0)

    def test_integer_check_and_smoke_reject_different_errors(self):
        altered = brute(self.table, self.observed)
        altered[-1, -1, 2] += 1
        with patch('night_search._cuda', return_value=altered):
            with self.assertRaises(AssertionError):
                search(self.table, self.observed, torch=object(), verify=True)
            altered[0, 2, 0] += 1
            with self.assertRaisesRegex(AssertionError, 'Hamming'):
                search(self.table, self.observed, torch=object(), verify=False)

    def test_cuda_matches_cpu_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Optional PyTorch installation absent')
        if not torch.cuda.is_available():
            self.skipTest('Optional CUDA device absent')
        before = torch.backends.cuda.matmul.allow_tf32
        got = search(self.table, self.observed, torch=torch, batch=4, verify=True)
        self.assertEqual(torch.backends.cuda.matmul.allow_tf32, before)
        np.testing.assert_array_equal(np.stack(got, axis=-1), brute(self.table, self.observed))


if __name__ == '__main__':
    unittest.main()
