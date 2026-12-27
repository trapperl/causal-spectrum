"""The sheet must show attempts in order and count hits outside the preview."""

from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from binary.sheet149 import render


class SheetTest(unittest.TestCase):
    def test_display_and_score_use_different_subsets(self):
        x = np.random.default_rng(149).integers(2, size=(10, 3, 4, 28, 28), dtype=np.uint8)
        hits = np.zeros(x.shape[:3], bool)

        def preview():
            stream = BytesIO()
            render(stream, x, hits)
            with Image.open(stream) as image:
                self.assertEqual(image.format, "PNG")
                return np.asarray(image)

        before = preview()
        for i, j, k in np.ndindex(10, 3, 3):
            top, left = 219 + 126*i, 152 + 386*j + 124*k
            tile = before[top:top+112:4, left:left+112:4, 0]
            np.testing.assert_array_equal(tile, 255*(1-x[i, j, k]))
        x[:, :, 3] ^= 1
        np.testing.assert_array_equal(preview(), before)
        hits[:, 1, 3] = True
        rows, cols, _ = np.nonzero(preview() != before)
        self.assertGreater(len(rows), 0)
        self.assertTrue((rows < 212).all())
        self.assertTrue(((cols >= 530) & (cols < 906)).all())

    def test_reject_incomplete_or_unmatched_inputs(self):
        x = np.zeros((10, 3, 3, 28, 28), np.uint8)
        hits = np.zeros(x.shape[:3], bool)
        for a, b in ((x[:, :, :2], hits[:, :, :2]), (x, hits[:9]), (x+2, hits)):
            with self.assertRaises(ValueError):
                render(BytesIO(), a, b)


if __name__ == "__main__":
    unittest.main()
