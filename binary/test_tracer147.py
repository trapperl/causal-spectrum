"""Check the 147 positive control without private data."""

import unittest
from unittest.mock import patch

import numpy as np

from binary import strokes146 as strokes, tracer147
from binary.overlap147 import SCALE


class TracerTest(unittest.TestCase):
    def test_source_pairing_and_unused_bank_limits(self):
        for smoke, first, count, tries, seed in [(True, 3016, 1, 3, 147100),
                                                (False, 3000, 16, 10, 147300)]:
            def source(path, **kwargs):
                i = strokes.ANIMALS.index(path.stem)
                x = np.zeros((3020, 28, 28), np.uint8)
                order = np.random.default_rng(i).permutation(len(x))
                x[order[first:first+count], np.arange(count), i] = 100
                return x

            def draw(x, donor, thresholds):
                self.assertEqual(x.shape, (1, 28, 28))
                self.assertFalse(donor.any())
                (j, i), = np.argwhere(x[0])
                rng = np.random.default_rng(seed+16*i+j)
                expected = rng.integers(strokes.SCALE, size=(tries, 28, 28), dtype=np.int64)
                np.testing.assert_array_equal(thresholds, expected)
                out = np.zeros((4, tries, 28, 28), np.uint8)
                out[0] = x
                # The second drawing has moved one row and can match another
                # source exactly. Only the generating source should count.
                out[0, 1] = np.roll(x[0], 1, axis=0)
                return out

            banks = np.zeros((10, 8, 32 if smoke else 128, 28, 28), np.uint8)
            for i in range(10):
                banks[i, 0, 7, 0, i] = 1
                banks[i, :, 8, 0, i] = 1
            with patch.object(np, "load", side_effect=source), patch.object(
                    strokes, "draw", side_effect=draw) as sampler:
                result = tracer147.trace(".", banks, smoke)
            self.assertEqual(sampler.call_count, 10*count)
            self.assertEqual(result.shape, (10, 9, 2, count*tries))
            self.assertEqual(result.dtype, np.int32)
            fixed = np.full((10, count*tries), SCALE)
            fixed[:, 1::tries] = 0
            np.testing.assert_array_equal(result[:, 0, 0], fixed)
            self.assertTrue((result[:, 0, 1] == SCALE).all())
            self.assertTrue((result[:, 1, 0, 0] == SCALE).all())
            self.assertFalse(result[:, 2:].any())


if __name__ == "__main__":
    unittest.main()
