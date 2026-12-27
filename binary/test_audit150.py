"""Matched-bank and pooling checks for experiment 150."""

import json
import unittest

import numpy as np

from binary import audit150


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.train = np.zeros((128, 28, 28), bool)
        self.train[:, 8, 4:14] = True
        self.unused = np.zeros((128, 28, 28), np.uint8)
        self.unused[:, 21, 8:11] = 1
        self.x = np.zeros((6, 9, 28, 28), np.uint8)
        for i, length in enumerate((10, 10, 5, 4, 6, 8, 10)):
            shift = int(i == 1)
            self.x[0, i, 8+shift, 4+shift:4+shift+length] = 1
        self.x[0, 8] = self.unused[0]
        self.x[1] = self.x[0, ::-1]
        self.x[5] = self.unused[0]

    def test_shift_cutoffs_and_literal_matches(self):
        flags, audit = audit150.measure(self.x, self.train, self.unused)
        self.assertEqual(list(audit), ["full", "fast", "random", "ink", "shuffled", "map"])
        self.assertEqual(flags.dtype, np.bool_)
        self.assertEqual(flags.shape, (6, 9))
        np.testing.assert_array_equal(flags[0], [1, 1, 1, 0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(flags[1], flags[0, ::-1])
        self.assertFalse(flags[2:].any())
        self.assertEqual(audit["fast"], dict(attempts=9, exact=2, duplicates=1, blank=1,
            train_sum=5_300_000, unused_sum=1_000_000, train_40=7, train_50=6,
            train_60=5, train_80=4, unused_50=1, ink=56))
        self.assertEqual(audit["full"], audit["fast"])
        self.assertEqual(audit["shuffled"]["blank"], 9)
        self.assertEqual(audit["map"]["unused_50"], 9)
        for j, mode in enumerate(audit):
            self.assertEqual(audit[mode]["train_50"], int(flags[j].sum()))

    def test_all_methods_including_random_use_both_full_banks(self):
        self.train[-1, :, :] = False
        self.train[-1, 2, 3] = True
        self.unused[-1, :, :] = 0
        self.unused[-1, 25, 24] = 1
        self.x.fill(0)
        self.x[:, 0] = self.train[-1]
        self.x[:, 1] = self.unused[-1]
        flags, audit = audit150.measure(self.x, self.train, self.unused)
        self.assertTrue(flags[:, 0].all())
        self.assertFalse(flags[:, 1:].any())
        for row in audit.values():
            self.assertEqual(row["exact"], 1)
            self.assertEqual(row["train_sum"], 1_000_000)
            self.assertEqual(row["unused_sum"], 1_000_000)

    def test_blank_and_no_wrapping(self):
        self.train.fill(False)
        self.train[0, 0, 0] = True
        self.x.fill(0)
        self.x[:, 0, 0, 27] = 1
        flags, audit = audit150.measure(self.x, self.train, self.unused)
        self.assertFalse(flags.any())
        for row in audit.values():
            self.assertEqual(row["exact"], 8)
            self.assertEqual(row["blank"], 8)
            self.assertEqual(row["duplicates"], 7)
            self.assertEqual(row["train_sum"], 0)

    def test_pooled_totals_keep_sets_separate(self):
        a = audit150.measure(self.x, self.train, self.unused)[1]
        b = audit150.measure(self.x[:, :3], self.unused, self.train)[1]
        together = audit150.combine([a, b, a])
        self.assertEqual(together, audit150.combine([audit150.combine([a, b]), a]))
        self.assertEqual(a, audit150.combine([a, audit150.combine([])]))
        self.assertEqual(together, json.loads(json.dumps(together, allow_nan=False)))
        for mode, row in together.items():
            for key, v in row.items():
                self.assertIs(type(v), int)
                self.assertEqual(v, 2*a[mode][key]+b[mode][key])
        self.assertEqual(together["shuffled"]["duplicates"], 2*8+2)
        del b["fast"]["attempts"]
        with self.assertRaises(ValueError):
            audit150.combine([a, b])

    def test_malformed_inputs(self):
        for args in [(self.x[:4], self.train, self.unused), (self.x, self.train[:8], self.unused),
                     (self.x, self.train, self.unused[:8]), (self.x*2, self.train, self.unused)]:
            with self.assertRaises(ValueError):
                audit150.measure(*args)


if __name__ == "__main__":
    unittest.main()
