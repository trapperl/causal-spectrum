"""136. Practice-only checks for public cross-validation features."""
from unittest import TestCase

import numpy as np

import bridge131
import except135
import holdout136 as h
import study135


class Holdout(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = bridge131.load_table()
        e, p, _ = study135.world.inputs('dust', 1, batch=8)
        *_, cls.k, cls.x = study135.observe(e, p, cls.table)

    def test_folds_cover_pairs_and_remove_only_one_axis(self):
        total = np.zeros_like(self.k, int)
        for fold in (0, 1):
            held, k, x = h._fold(self.k, self.x, fold)
            self.assertFalse((k & held).any() or (x & held).any())
            np.testing.assert_array_equal(k | held, self.k)
            np.testing.assert_array_equal(x, k & self.x)
            self.assertTrue(k.any(-1)[held.any(-1)].all())
            total += held
        np.testing.assert_array_equal(total.sum(-1), self.k.all(-1).astype(int))

    def test_target_flips_cannot_change_own_fold_predictions(self):
        for fold in (0, 1):
            held, k, x = h._fold(self.k, self.x, fold)
            shifted = h._fold(self.k, self.x ^ held, fold)
            for a, b in zip((held, k, x), shifted, strict=True):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(h._predict(k, x, self.table),
                            h._predict(*shifted[1:], self.table), strict=True):
                np.testing.assert_array_equal(a, b)

    def test_matches_original_and_count_without_cluster_veto(self):
        expected = np.zeros((2, len(self.k)), int)
        absolute = np.zeros_like(expected)
        for fold in (0, 1):
            held, k, x = h._fold(self.k, self.x, fold)
            maps, info = except135.complete(k, x, self.table)
            old, count, use = h._predict(k, x, self.table)
            np.testing.assert_array_equal(use, info['eligible'])
            for j, q in enumerate((old, count)):
                np.testing.assert_array_equal(q >= h.model.Q//2, maps[:, j])
                expected[j] += (held & (maps[:, j] ^ self.x)).sum((1, 2, 3))
                for i in range(len(k)):
                    target = self.x[i][held[i]] * h.model.Q
                    absolute[j, i] += np.abs(q[i][held[i]]-target).sum()
        result = h.features(self.k, self.x, self.table)
        self.assertEqual(tuple(result), h.NAMES)
        np.testing.assert_array_equal(result['hold_tests'], self.k.all(-1).sum((1, 2)))
        self.assertGreater(result['hold_eligible'].sum(), 0)
        for j, name in enumerate(('original', 'count')):
            np.testing.assert_array_equal(result[f'hold_{name}_wrong'], expected[j])
            np.testing.assert_array_equal(result[f'hold_{name}_abs'], np.rint(absolute[j]/64))
        np.testing.assert_array_equal(result['hold_advantage'],
                                      18432+np.rint((absolute[0]-absolute[1])/128))
        np.testing.assert_array_equal(result['hold_count_only']-result['hold_original_only'],
                                      expected[0]-expected[1])
        self.assertTrue(all(v.dtype == np.int64 and ((0 <= v) & (v < 65536)).all()
                            for v in result.values()))

    def test_no_pairs_no_test_and_no_unobserved_positive(self):
        k = np.zeros_like(self.k)
        k[..., 0] = True
        x = k & self.x
        result = h.features(k, x, self.table)
        for name, value in result.items():
            np.testing.assert_array_equal(value, 18432 if name == 'hold_advantage' else 0)
        x[0, 0, 0, 1] = True
        with self.assertRaises(ValueError):
            h.features(k, x, self.table)

    def test_batch_independence(self):
        full = h.features(self.k, self.x, self.table)
        part = h.features(self.k[3:5], self.x[3:5], self.table)
        for key in part:
            np.testing.assert_array_equal(full[key][3:5], part[key])
