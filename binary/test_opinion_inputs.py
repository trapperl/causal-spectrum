"""Check controlled dependence, paired noise and separation of panels."""
import unittest

import numpy as np

from night_world import make
from opinion_inputs import opinions


class SecondOpinionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = make(89201, 15000, 'tiny', stress=True, split='test')
        cls.panels = opinions(cls.world, 89201)

    def test_twin_independence_and_shared_fault(self):
        w, p = self.world, self.panels
        fault = np.flatnonzero(w['family'] == 4)
        inv = w['twin'][fault]
        np.testing.assert_array_equal(p['level'][inv], p['level'][fault])
        np.testing.assert_array_equal(p['independent'][inv], 1-p['independent'][fault])
        np.testing.assert_array_equal(p['shared'][inv], p['shared'][fault])
        for mode in ('shared', 'half'):
            ok = w['family'] != 4
            np.testing.assert_array_equal(p[mode][ok], p['independent'][ok])
        changed = (p['half'][fault] != p['independent'][fault]).sum(1)
        self.assertEqual(int((changed == 7).sum()), len(fault)//2)
        self.assertEqual(int((changed == 0).sum()), len(fault)//2)

    def test_noise_balance_and_fresh_feedback(self):
        w, p = self.world, self.panels
        primary = w['observed'][:, :7] ^ w['clean'][:, :7]
        primary[w['family'] == 4] ^= 1
        secondary = p['independent'] ^ w['clean'][:, :7]
        future = p['feedback'] ^ w['clean'][:, 96:128]
        for level in (10, 20, 30):
            take = p['level'] == level
            np.testing.assert_array_equal(np.bincount(w['family'][take]), 1000)
            e = secondary[take]
            self.assertAlmostEqual(e.mean(), level/100, delta=.01)
            self.assertAlmostEqual((e[:, :-1] & e[:, 1:]).mean(), (level/100)**2, delta=.01)
            self.assertAlmostEqual((e & primary[take]).mean(), level/100 * primary[take].mean(),
                                   delta=.007)
        self.assertAlmostEqual(future.mean(), .10, delta=.005)
        self.assertAlmostEqual((future[:, :7] & secondary).mean(), .1*secondary.mean(), delta=.005)

    def test_repeatability_nonmutation_and_panel_separation(self):
        w = make(89202, 157, 'tiny', stress=True)
        saved = {k: a.copy() for k, a in w.items() if isinstance(a, np.ndarray)}
        p = opinions(w, 341)
        self.assertEqual(set(p), {'independent', 'half', 'shared', 'feedback', 'level'})
        again = opinions(w, 341)
        for k, a in saved.items():
            np.testing.assert_array_equal(w[k], a)
        for k, a in p.items():
            self.assertEqual(a.dtype, np.int8)
            self.assertEqual(a.shape, (157,) if k == 'level' else (157, 32 if k == 'feedback' else 7))
            np.testing.assert_array_equal(a, again[k])
            if k != 'level':
                self.assertTrue(np.isin(a, [0, 1]).all())
        self.assertFalse(np.array_equal(p['feedback'], opinions(w, 342)['feedback']))
        w['clean'][:, 7:96] ^= 1
        w['clean'][:, 128:] ^= 1
        w['observed'] ^= 1
        adjusted = opinions(w, 341)
        for k, a in p.items():
            np.testing.assert_array_equal(a, adjusted[k])
        w['clean'][:, 96:128] ^= 1
        adjusted = opinions(w, 341)
        for k, a in p.items():
            np.testing.assert_array_equal(1-a if k == 'feedback' else a, adjusted[k])

    def test_random_family_is_free_of_shared_faults(self):
        for n in (1, 150):
            w = make(89203, n, 'tiny', stress=False)
            p = opinions(w, 44)
            np.testing.assert_array_equal(p['shared'], p['independent'])
            np.testing.assert_array_equal(p['half'], p['independent'])
            if n == 150:
                for f in range(5):
                    levels = p['level'][w['family'] == f]
                    np.testing.assert_array_equal(np.sort(levels), np.repeat([10, 20, 30], 10))


if __name__ == '__main__':
    unittest.main()
