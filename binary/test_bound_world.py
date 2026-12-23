"""Check held-out behavior classes, paired information and noise placement."""
import unittest

import numpy as np

from bound_bank import library
from bound_world import make, GROUPS
from sheet_world import ROWS


class BoundWorldTests(unittest.TestCase):
    def test_rows_and_sampling(self):
        self.assertEqual(GROUPS, ('known', 'composed', 'bad_demo', 'noisy', 'exception',
                                  'unseen', 'twin_a', 'twin_b'))
        n = 31
        w = make(715000, n)
        self.assertEqual(set(w), {'truth', 'observed', 'demos', 'available', 'order'})
        for name, data in w.items():
            self.assertEqual(data.shape, (8*n, 16 if name == 'demos' else 64))
            if name in ('truth', 'observed'):
                self.assertEqual(data.dtype, np.uint8)
                self.assertTrue((data < 4).all())
            elif name == 'available':
                self.assertEqual(data.dtype, np.bool_)
            else:
                self.assertEqual(data.dtype, np.int64)
        self.assertTrue((w['available'].sum(axis=1) == 48).all())
        self.assertTrue(np.take_along_axis(w['available'], w['demos'], axis=1).all())
        self.assertTrue((w['demos'] >= 0).all())
        self.assertTrue((np.diff(np.sort(w['demos'], axis=1), axis=1) > 0).all())
        self.assertTrue((np.sort(w['order'], axis=1) == np.arange(64)).all())

    def test_noise_only_on_designated_examples(self):
        n = 256
        w = make(715001, n)
        mismatch = w['truth'] != w['observed']
        self.assertFalse(mismatch[:2*n].any())
        self.assertFalse(mismatch[4*n:].any())
        self.assertTrue((mismatch[2*n:3*n].sum(axis=1) == 1).all())
        bad = np.take_along_axis(mismatch, w['demos'], axis=1)
        self.assertTrue((bad[2*n:3*n].sum(axis=1) == 1).all())
        noisy = mismatch[3*n:4*n]
        self.assertLess(abs(noisy.mean() - .1), .02)
        self.assertTrue((noisy & ~w['available'][3*n:4*n]).any())
        self.assertTrue(bad[3*n:4*n].any())

    def test_outside_cases(self):
        bank, cutoff = library()
        old, extra = set(map(bytes, bank[:cutoff])), set(map(bytes, bank[cutoff:]))
        w = make(715002, 48)
        basic, deep, bad, noisy, exception, unseen, a, b = np.split(w['truth'], 8)
        for group in (basic, bad):
            self.assertTrue(old.issuperset(map(bytes, group)))
        for group in (deep, noisy):
            self.assertTrue(extra.issuperset(map(bytes, group)))
        full = old | extra
        for group in (a, b):
            self.assertTrue(full.issuperset(map(bytes, group)))
        for group in (exception, unseen):
            self.assertTrue(full.isdisjoint(map(bytes, group)))
        for y in exception:
            self.assertEqual((bank[:cutoff] != y).sum(axis=1).min(), 1)
        means = set(map(bytes, ((bank[:cutoff, None, :] + ROWS.T)//2).reshape(-1,64)))
        self.assertTrue(means.issuperset(map(bytes, unseen)))

    def test_twins_indistinguishable_on_entire_visible_domain(self):
        n = 121
        w = make(715003, n)
        for name in ('available', 'order', 'demos'):
            np.testing.assert_array_equal(w[name][-2*n:-n], w[name][-n:])
        a, b = np.split(w['truth'][-2*n:], 2)
        diff = (a != b).sum(axis=1)
        self.assertTrue(((1 <= diff) & (diff <= 16)).all())
        mask = w['available'][-n:]
        x, y = np.split(w['observed'][-2*n:], 2)
        np.testing.assert_array_equal(x[mask], y[mask])
        self.assertEqual({bytes(r) < bytes(s) for r,s in zip(a,b)}, {True,False})

    def test_repeatability_and_input_checks(self):
        w = make(15, 1)
        self.assertFalse(np.shares_memory(w['truth'], w['observed']))
        w['truth'][:] = 0
        a, b = make(15, 1), make(15, 1)
        self.assertTrue(a['truth'].any())
        for k in a:
            self.assertFalse(np.shares_memory(a[k], b[k]))
            np.testing.assert_array_equal(a[k], b[k])
        for args in ((0,0), (-1,1), (0,-1)):
            with self.assertRaises(ValueError):
                make(*args)


if __name__ == '__main__':
    unittest.main()
