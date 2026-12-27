"""Compare the packed overlap scorer with scalar sets in unbounded space."""

from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from binary.overlap147 import nearest


def _oracle(queries, bank):
    refs = [set(zip(*x.nonzero())) for x in bank]
    fixed, shifted = [], []
    for query in queries:
        points = set(zip(*query.nonzero()))
        scores = {}
        for offset in product((-1, 0, 1), repeat=2):
            dy, dx = offset
            moved = {(y+dy, x+dx) for y, x in points}
            scores[offset] = max(Fraction(len(moved & z), len(moved | z) or 1) for z in refs)
        fixed.append(int(1_000_000*scores[0, 0]))
        shifted.append(int(1_000_000*max(scores.values())))
    return fixed, shifted


class OverlapTest(unittest.TestCase):
    def test_exact_thresholds_and_equal_fractions(self):
        for n, k, expected in [(5, 4, 800000), (10, 8, 800000), (10, 9, 900000),
                               (10, 10, 1000000), (3, 2, 666666), (784, 784, 1000000)]:
            bank = np.zeros((1, 28, 28), dtype=np.uint8)
            bank.flat[:n] = 1
            query = np.zeros_like(bank)
            query.flat[:k] = 1
            fixed, shifted = nearest(query, bank)
            self.assertEqual(fixed.dtype.kind, "i")
            self.assertEqual(shifted.dtype.kind, "i")
            np.testing.assert_array_equal((fixed, shifted), [[expected], [expected]])

    def test_off_canvas_ink_and_no_wrap(self):
        bank = np.zeros((1, 28, 28), dtype=bool)
        bank[0, 1:3, 0] = True
        queries = np.zeros((3, 28, 28), dtype=bool)
        queries[0, 1:3, 1] = queries[0, 3, 0] = True
        queries[1, 1:3, 27] = True
        queries[2, 2:4, 1] = True
        np.testing.assert_array_equal(nearest(queries, bank),
                                      [[0, 0, 0], [666666, 0, 1000000]])
        np.testing.assert_array_equal(nearest(bank, queries[:1]), [[0], [666666]])

    def test_scalar_oracle_and_bank_order(self):
        rng = np.random.default_rng(147)
        query = rng.random((37, 28, 28)) < 0.13
        bank = rng.random((17, 28, 28)) < 0.22
        query[0] = bank[1] = False
        truth = _oracle(query, bank)
        np.testing.assert_array_equal(nearest(query, bank), truth)
        np.testing.assert_array_equal(nearest(query, bank[::-1]), truth)

    def test_final_bank_batch_and_blanks(self):
        bank = np.zeros((4097, 28, 28), dtype=np.int32)
        bank[-1, 10, 10] = 1
        np.testing.assert_array_equal(nearest(bank[-2:], bank),
                                      [[0, 1000000], [0, 1000000]])
        np.testing.assert_array_equal(nearest(bank[-2:], bank[:1]), np.zeros((2, 2)))
        self.assertEqual(nearest(bank[:0], bank)[0].shape, (0,))
        with self.assertRaises(ValueError):
            nearest(bank[:1], bank[:0])
        with self.assertRaises(ValueError):
            nearest(bank[-1:]*2, bank[:1])
        with self.assertRaises(ValueError):
            nearest(bank[-1:], bank[:1, :, :27])


if __name__ == "__main__":
    unittest.main()
