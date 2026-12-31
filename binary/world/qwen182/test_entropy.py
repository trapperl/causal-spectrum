"""Small bit-pattern oracles for the CPU-only 182 scan."""
from collections import Counter
import json
from math import log2
import unittest

import numpy as np

from .entropy import CHUNK, WORDS, combine, histogram, summarize


class EntropyTests(unittest.TestCase):
    def test_signed_zero_and_marginals(self):
        zeros = summarize(histogram(np.array([0, 0x8000], dtype=np.uint16)))
        self.assertEqual(zeros["joint_bits_per_weight"], 1.)
        self.assertEqual(zeros["sign_bits_per_weight"], 1.)
        self.assertEqual(zeros["exponent_bits_per_weight"], 0.)
        self.assertEqual(zeros["fraction_bits_per_weight"], 0.)
        # Correlating all fields makes their separate code cost three times as much.
        paired = summarize(histogram(np.array([[0x3f80, 0xc001]]*8, dtype=np.uint16)))
        self.assertEqual(paired["joint_ideal_bytes"], 2.)
        self.assertEqual(paired["separate_ideal_bytes"], 6.)

    def test_raw_bits_across_chunk_and_batch_boundaries(self):
        x = np.arange(2*CHUNK + 32, dtype=np.uint16).reshape(-1, 32)
        before = x.copy()
        x.flags.writeable = False
        h = histogram(x[:11])
        h += histogram(x[11:])
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(h, np.bincount(x.ravel().astype(int)))
        self.assertEqual(h.dtype, np.int64)
        row = summarize(histogram(np.arange(WORDS, dtype=np.uint16)))
        for field, value in (("sign", 1), ("exponent", 8), ("fraction", 7),
                             ("joint", 16), ("separate", 16)):
            self.assertEqual(row[field+"_bits_per_weight"], value)
        self.assertEqual(row["joint_ideal_bytes"], row["raw_bytes"])

    def test_independent_counter_and_large_counts(self):
        data = [0, 0x8000, 0x7f80, 0x7f81, 0xff80, 0x3f80, 0x40ff, 0x40ff, 0x40ff]
        row = summarize(histogram(np.array(data, dtype=np.uint16)) * (1 << 32))
        self.assertEqual(row["parameters"], len(data) * (1 << 32))
        for field, shift, mask in (("sign", 15, 1), ("exponent", 7, 255),
                                   ("fraction", 0, 127), ("joint", 0, 65535)):
            h = Counter((v >> shift) & mask for v in data)
            expected = sum(n/len(data) * log2(len(data)/n) for n in h.values())
            self.assertAlmostEqual(row[field+"_bits_per_weight"], expected)
        json.dumps(row, allow_nan=False)

    def test_tensor_specific_costs(self):
        a = summarize(histogram(np.zeros(4, dtype=np.uint16)))
        b = summarize(histogram(np.ones(8, dtype=np.uint16)))
        c = summarize(histogram(np.arange(4, dtype=np.uint16)))
        self.assertEqual(combine([a, b])["joint_ideal_bytes"], 0.)
        both = combine([a, b, c])
        self.assertEqual(both, combine([combine([a, b]), c]))
        self.assertEqual(both["tensors"], 3)
        self.assertEqual(both["parameters"], 16)
        self.assertEqual(both["joint_bits_per_weight"], .5)
        self.assertEqual(both["joint_ideal_bytes"], 1.)
        self.assertEqual(both["separate_ideal_bytes"], 1.)
        self.assertTrue(all(type(v) in (float, int) for v in both.values()))
        json.dumps(both, allow_nan=False)

    def test_wrong_input(self):
        for x in (np.ones(2, dtype=np.float16), np.ones(4, dtype=np.uint16)[::2],
                  np.ones((1, 2, 3), dtype=np.uint16)):
            with self.assertRaises(ValueError):
                histogram(x)
        for h in (np.ones(WORDS), np.zeros(WORDS, np.int64), -np.ones(WORDS, np.int64),
                  np.ones(WORDS-1, np.int64)):
            with self.assertRaises(ValueError):
                summarize(h)
        with self.assertRaises(ValueError):
            combine([])
