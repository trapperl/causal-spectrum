"""Check the comparison sheet with synthetic tiles and scores only."""

from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from binary.sheet150 import render


class SheetTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(150)
        self.drawings = rng.integers(2, size=(10, 6, 2, 28, 28), dtype=np.uint8)
        self.scores = dict(map=1550, fast=1640, shuffled=1570, ink=1590, full=1410, random=1480)

    def preview(self):
        out = BytesIO()
        render(out, self.drawings, self.scores, 3200)
        with Image.open(out) as image:
            self.assertEqual(image.format, "PNG")
            return np.asarray(image)

    def test_every_tile_in_order(self):
        sheet = self.preview()
        for i, j, k in np.ndindex(10, 6, 2):
            top, left = 268 + 128*i, 154 + 252*j + 118*k
            pixels = sheet[top:top+112:4, left:left+112:4, 0]
            np.testing.assert_array_equal(pixels, 255*(1-self.drawings[i, j, k]))

    def test_all_set_scores_use_named_columns(self):
        before = self.preview()
        self.scores["shuffled"] = 3200
        rows, cols, _ = np.nonzero(self.preview() != before)
        self.assertGreater(len(rows), 0)
        self.assertTrue(((rows >= 194) & (rows < 228)).all())
        self.assertTrue(((cols >= 1156) & (cols < 1398)).all())

    def test_reject_bad_tiles_and_counts(self):
        x, scores = self.drawings, self.scores
        for images, counts, n in [(x[:, :, :1], scores, 3200), (x+2, scores, 3200),
                                  (x, {}, 3200), (x, scores, 0), (x, scores, 1639),
                                  (x, dict(scores, map=-1), 3200)]:
            with self.assertRaises(ValueError):
                render(BytesIO(), images, counts, n)


if __name__ == "__main__":
    unittest.main()
