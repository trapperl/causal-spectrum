"""Exact storage and reconstruction tests, including empty and rare cells."""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np

from binary import counts146 as c, pictures146, strokes146


class CountsTest(unittest.TestCase):
    def check_round_trip(self, n, k, often):
        for mode, b, report in c.encode(n, k, often, label=3, first=40):
            self.assertEqual(len(b), report["bytes"])
            stream = BytesIO(b)
            label, first, freq, seen, ink = c.decode(stream)
            self.assertIsNone(c.decode(stream))
            self.assertEqual((label, first), (3, 40))
            for actual, expected in zip((seen, ink, freq), (n, k, often), strict=True):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(report["leaves"], np.count_nonzero(n))
            if mode == "shared":
                self.assertEqual(report["entries"], len(set(zip(n[n > 0], k[n > 0]))))
            with self.assertRaises(ValueError):
                c.decode(BytesIO(b[:-1]))

    def test_empty_styles_and_count_widths(self):
        for value in (0, 1, 255, 256, 65535, 65536, 70000):
            n = np.zeros((6, 1024), np.int32)
            n[:3, -1] = value
            self.check_round_trip(n, n//2, np.array([value, 0]))

    def test_dictionary_indices_widen(self):
        # 300 distinct count pairs and direct key 1023.
        n = np.zeros((2, 1024), np.int32)
        n[:, -300:] = np.arange(1, 301)
        self.check_round_trip(n, n//3, np.array([45150]))
        self.assertEqual([c.width(x) for x in (255, 256, 65535, 65536)], [1, 2, 2, 4])

    def test_marginals_against_independent_histograms(self):
        rng = np.random.default_rng(14602)
        code = rng.integers(0, 1024, size=(7, 810))
        values = rng.integers(0, 2, size=code.shape)

        def reference(bits):
            out = []
            for v in (np.ones_like(values), values):
                out.append(np.array([np.bincount(row % (1 << bits), weights=val,
                                                 minlength=1 << bits)
                                     for row, val in zip(code, v, strict=True)], dtype=np.int32))
            return out

        n, k = reference(10)
        self.check_round_trip(n, k, np.full(7, 810))
        for bits, a, b in c.levels(n, k):
            x, y = reference(bits)
            np.testing.assert_array_equal(a, x)
            np.testing.assert_array_equal(b, y)

    def test_invalid_counts(self):
        a = np.zeros((2, 1024), np.int32)
        for n, k, often in ((a, a+1, [0]), (a, a, [1]), (a, a-1, [0]), (a+.1, a, [0])):
            with self.assertRaises(ValueError):
                list(c.encode(n, k, np.array(often)))

    def test_same_empirical_fraction_is_unsafe(self):
        def smooth(n, k, p):
            return (k+8*p)/(n+8)
        q = Fraction(1, 4)
        self.assertEqual(smooth(2, 1, q), Fraction(3, 10))
        self.assertEqual(smooth(4, 2, q), Fraction(1, 3))
        self.assertNotEqual(smooth(2, 1, q), smooth(2, 1, 1-q))
        self.assertEqual(c.LEVELS, strokes146.LEVELS)

    def test_public_fixture(self):
        with tempfile.TemporaryDirectory() as folder:
            r = pictures146.rabbits(Path(folder))
            self.assertEqual((r["generated_drawings"], r["occupied_styles"]), (80, 58))
            s = r["storage"]
            self.assertEqual((s["leaves"], s["occupied"]), (53710, 253143))
            self.assertEqual((s["shared"]["entries"], s["sparse"]["entries"]), (59, 53710))
            self.assertTrue(s["equal_counts"])


if __name__ == "__main__":
    unittest.main()
