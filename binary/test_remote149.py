"""Direct coordinate checks for the 149 natural-translation comparison."""

from collections import Counter
import unittest

import numpy as np

from binary import remote149 as study
from binary.strokes146 import NEAR


def _oracle(train, y, x):
    near, n, k, gn, gk = (Counter() for _ in range(5))
    for image in train:
        for r, s in np.ndindex(28, 28):
            c = sum(int(image[r+dy, s+dx]) << bit for bit, (dy, dx) in enumerate(NEAR)
                    if 0 <= r+dy < 28 and 0 <= s+dx < 28)
            if max(abs(r-y), abs(s-x)) <= 6:
                near[c] += 1
            elif r >= 2 and 3 <= s <= 25:
                group = (c % 4, c.bit_count())
                n[c] += 1
                k[c] += int(image[r, s])
                gn[group] += 1
                gk[group] += int(image[r, s])
    for c in range(1024):
        g = (c % 4, c.bit_count())
        ok = (y >= 2 and 3 <= x <= 25 and c not in (0, 1023)
              and not near[c] and 0 < n[c] < gn[g])
        yield near[c], n[c], k[c], gn[g], gk[g], ok


class RemoteTest(unittest.TestCase):
    def test_footprints_and_groups(self):
        mask = np.zeros((28, 28), bool)
        mask[2:, 3:26] = True
        np.testing.assert_array_equal(study.FULL, mask.ravel())
        self.assertEqual(study.FULL.dtype, np.bool_)
        self.assertEqual(study.GROUP.shape, (1024,))
        self.assertEqual(len(set(study.GROUP)), 36)
        groups = {}
        for c, label in enumerate(study.GROUP):
            key = c & 3, c.bit_count()
            self.assertEqual(groups.setdefault(key, label), label)

    def test_occurrence_and_ink_counts_against_scalar_oracle(self):
        train = (np.random.default_rng(149).random((8, 28, 28)) < .19).astype(np.uint8)
        train[0] = 1
        train[1] = train[2]
        out = study.build(train)
        tables = (out.near, out.n, out.k, out.group_n, out.group_k, out.eligible)
        for table in tables:
            self.assertEqual(table.shape, (784, 1024))
        self.assertEqual(out.eligible.dtype, np.bool_)
        for table in tables[:-1]:
            self.assertIn(table.dtype, (np.int32, np.int64))
        for y, x in [(0, 0), (27, 27), (2, 3), (12, 16), (27, 25)]:
            expected = np.array(list(_oracle(train, y, x))).T
            for a, b in zip(tables, expected, strict=True):
                np.testing.assert_array_equal(a[y*28+x], b)
        self.assertTrue(out.eligible.any())
        self.assertFalse(out.eligible[:, [0, 1023]].any())
        self.assertFalse(out.eligible[~study.FULL].any())

    def test_chebyshev_boundary_and_group_control(self):
        train = np.zeros((8, 28, 28), bool)
        train[:, 9, 11] = True  # Code 4 occurs exactly once per image at (10, 12).
        out = study.build(train)
        for dy, dx in [(6, 0), (0, 6), (6, 6)]:
            p = (10+dy)*28 + 12+dx
            self.assertEqual((out.near[p, 4], out.n[p, 4]), (8, 0))
            self.assertFalse(out.eligible[p, 4])
        for dy, dx in [(7, 0), (0, 7), (7, 7)]:
            p = (10+dy)*28 + 12+dx
            self.assertEqual((out.near[p, 4], out.n[p, 4]), (0, 8))
            self.assertGreater(out.group_n[p, 4], 8)
            self.assertTrue(out.eligible[p, 4])
        # For a lone inked left neighbor there is no other pattern in its group.
        p = 20*28 + 20
        self.assertEqual((out.n[p, 1], out.group_n[p, 1]), (8, 8))
        self.assertFalse(out.eligible[p, 1])

    def test_padded_centers_can_only_supply_near_evidence(self):
        train = np.zeros((8, 28, 28), np.uint8)
        train[:, 0, (0, 27)] = 1
        out = study.build(train)
        self.assertEqual(out.near[0, 1], 8)
        # A wrapped (0, 27) would give (1, 0) a false left neighbor.
        self.assertEqual(out.near[0, 2], 8)
        self.assertEqual(out.near[0, 3], 0)
        self.assertEqual(out.near[27, 1], 0)
        self.assertEqual(out.near[0].sum(), 8*7*7)
        self.assertFalse(out.n[:, 1].any())
        self.assertEqual(out.near[-1, 1], 0)
        self.assertFalse(out.k.any())

    def test_reject_invalid_sketches(self):
        train = np.zeros((8, 28, 28), np.uint8)
        for bad in (train[:7], train[:, :, :-1], train+2, train.astype(float)):
            with self.assertRaises(ValueError):
                study.build(bad)


if __name__ == "__main__":
    unittest.main()
