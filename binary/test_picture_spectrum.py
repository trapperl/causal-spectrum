"""Tests on installed letters and, if checked out, the public rabbit plate."""
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from picture_spectrum import Pictures
from picture_spectrum_run import glyphs, rabbits


class PictureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            records = list(glyphs())
        except OSError as exc:
            raise unittest.SkipTest(str(exc))
        cls.x = np.stack([a for dev, _, a in records if not dev])
        cls.tags = [tag for dev, tag, _ in records if not dev]
        cls.m = Pictures(cls.x, cls.tags)

    def test_discovered_partition(self):
        m = self.m
        slots = [slot for g in m.groups for slot in g]
        self.assertEqual(sorted(slots), np.flatnonzero((self.x != self.x[0]).any(axis=0)).tolist())
        self.assertTrue(any(len(g) > 1 for g in m.groups))
        self.assertEqual(len(m.evidence), len(slots) - 1)
        for i, j, n00, n01, n10, n11 in m.evidence:
            self.assertEqual(len(self.x), n00 + n01 + n10 + n11)

    def test_full_page_certificate_and_questions(self):
        m = self.m
        raw = {}
        for b in range(len(m.groups)):
            table = {}
            for tag, row in zip(self.tags, m.codes):
                context = (tag, row[:b] + row[b+1:])
                table.setdefault(row[b], Counter())[context] += 1
            for code, counts in table.items():
                key = (b, code)
                if m.page_table.label(key) is not None:
                    raw[key] = counts
        for (b, first), x in raw.items():
            for (j, second), y in raw.items():
                same = b == j and all(x[k]*sum(y.values()) == y[k]*sum(x.values())
                                      for k in x.keys() | y.keys())
                self.assertEqual(m.page_table.label((b, first)) ==
                                 m.page_table.label((j, second)), same)
        for b, first, second, q in m.witnesses:
            self.assertNotEqual(m.table.row((b, first), q), m.table.row((b, second), q))

    def test_replay_samples_and_hidden_block(self):
        m = self.m
        image, trace = m.draw(self.tags[0], 0)
        np.testing.assert_array_equal(image, m.draw(self.tags[0], 0)[0])
        for source, part in zip(trace, m.groups, strict=True):
            np.testing.assert_array_equal(image.flat[list(part)], self.x[source].flat[list(part)])
        y = self.x[0].copy()
        y.flat[list(m.groups[0])] ^= True
        np.testing.assert_array_equal(m.restore(y, self.tags[0], 0),
                                      m.restore(self.x[0], self.tags[0], 0))

    def test_provenance(self):
        path = Path(__file__).resolve().parents[1] / 'results/pictures/rabbit-closest.png'
        if not path.is_file():
            self.skipTest('published plate not checked out')
        images = list(rabbits(path))
        self.assertEqual(sum(not dev for dev, _, _ in images), 8)
        self.assertEqual(len({x.tobytes() for _, _, x in images}), 10)


if __name__ == '__main__':
    unittest.main()
