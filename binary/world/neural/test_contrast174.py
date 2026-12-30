import unittest

import numpy as np
from contrast174 import contrast


class TestContrast(unittest.TestCase):
    def test_disjoint_and_conditional(self):
        src = np.repeat(np.arange(30), 24)
        f = src//10
        bit = (src % 2).astype(np.uint8)
        known = np.ones(len(src), bool)
        err = (bit[:, None].astype(np.float32)-.5)*np.ones((1, 128), np.float32)
        np.testing.assert_allclose(contrast(bit, known, src, f, err), (32., .5))
        self.assertIsNone(contrast(bit, known, src, f, np.ones_like(err)))
        # A perfect fit failing either confirmation is rejected.
        for fold in (1, 2):
            bad = err.copy()
            bad[f == fold] *= -1
            self.assertIsNone(contrast(bit, known, src, f, bad))
        # Repeating many windows of too few recordings cannot provide support.
        self.assertIsNone(contrast(bit, src < 26, src, f, err))
        self.assertIsNone(contrast(bit, bit != 0, src, f, err))
        # Shrinking coverage of half the sources must not change the fit.
        partial = known.copy().reshape(30, 24)
        partial[::2, 1:] = False
        self.assertAlmostEqual(contrast(bit, partial.ravel(), src, f, err)[1], .5)
        with self.assertRaises(ValueError):
            contrast(bit, known, src, f, np.full_like(err, np.nan))


if __name__ == '__main__':
    unittest.main()
