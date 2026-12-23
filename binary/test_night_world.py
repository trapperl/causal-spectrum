"""Checks for adaptive evidence histories, split membership and matched faults."""
from itertools import combinations
import unittest

import numpy as np

from discovery_policy import output
from night_world import _bank, make


class WorldTests(unittest.TestCase):
    def test_actual_bank_and_strict_word_boundaries(self):
        d = make(777, 90)
        table = d['table']
        self.assertEqual(table.shape, (96190, 192))
        self.assertEqual(d['spec']['recurring'], 49)
        self.assertTrue(((2 <= d['prior_id']) & (d['prior_id'] < 51)).all())
        rules, _, _ = _bank('full')
        w = d['words']
        self.assertEqual(len(w), len(set(w)))
        self.assertTrue(all(8 <= len(t) <= 28 for t in w[:128]))
        self.assertTrue(all(36 <= len(t) <= 64 for t in w[128:]))
        self.assertTrue(all(0 <= a < 3 for t in w for a in t))
        for k in np.unique(d['prior_id']):
            np.testing.assert_array_equal(table[k], [output(rules[k-2], word) for word in w])
        for key in ('prior', 'clean', 'observed'):
            self.assertEqual(d[key].shape, (90, 192))
            self.assertEqual(d[key].dtype, np.int8)
            self.assertTrue(np.isin(d[key], (0, 1)).all())
        np.testing.assert_array_equal(d['prior'], table[d['prior_id']])

    def test_targets_exclude_unary_and_equivalent_cross_split_pairs(self):
        rules, _, pools = _bank('tiny')
        d = make(776, 300, 'tiny')
        self.assertEqual(d['table'].shape, (298, 192))
        for a, b in combinations(pools.values(), 2):
            self.assertFalse(set(a) & set(b))
        self.assertGreaterEqual(min(min(g) for g in pools.values()), 2+2*len(rules))
        # Replay each pair on its entire reachable state product and compare
        # canonical behaviors, including complements, independently of the panel.
        from reuse_bank import canonical
        from reuse_policy import combine
        gates = [g for g in range(16) if g not in (0, 3, 5, 10, 12, 15)]
        pairs = list(combinations(rules, 2))
        seen = {}
        for split, pool in pools.items():
            for k in pool:
                i, j = divmod(k-(2+2*len(rules)), 10)
                rule = canonical(combine(*pairs[i], gates[j]))
                fingerprint = (tuple(map(tuple, rule['next'])),
                               tuple(v ^ rule['out'][0] for v in rule['out']))
                self.assertEqual(seen.setdefault(fingerprint, split), split)

    def test_families_balance_replay_and_noise(self):
        for stress in (False, True):
            d = make(775, 3008, 'tiny', stress, 'test')
            family, noise = d['family'], d['noise']
            levels = (5, 15, 30) if stress else (0, 10, 20)
            counts = np.array([[np.count_nonzero((family == f) & (noise == level))
                                for level in levels] for f in range(5)])
            self.assertEqual(counts.sum(), len(family))
            self.assertLessEqual(np.ptp(counts), 1)
            self.assertLessEqual(np.ptp(counts.sum(0)), 1)
            self.assertLessEqual(np.ptp(counts.sum(1)), 1)
            y, p = d['clean'], d['prior']
            changes = y ^ p
            np.testing.assert_array_equal(changes[family == 0], 0)
            np.testing.assert_array_equal(changes[family == 1], 1)
            pair = family == 2
            np.testing.assert_array_equal(y[pair], d['table'][d['target_id'][pair]])
            self.assertTrue(set(d['target_id'][pair]) <= set(_bank('tiny')[2]['test']))
            self.assertTrue(((changes[pair, :96].sum(1) > 0) &
                             (changes[pair, :96].sum(1) < 96)).all())
            k = 2 if stress else 1
            endings = [w[-k:] for w in d['words']]
            for mask in changes[family == 3]:
                accepted = {w for w, bit in zip(endings, mask) if bit}
                self.assertEqual(len(accepted), 1)
                np.testing.assert_array_equal(mask, [w in accepted for w in endings])
            if not stress:
                self.assertAlmostEqual(changes[family == 4].mean(), 0.5, delta=.01)
            error = y ^ d['observed']
            if stress:
                error[family == 4] ^= 1
            for rate in levels:
                subset = error[noise == rate]
                self.assertAlmostEqual(subset.mean(), rate/100, delta=.01)
                self.assertAlmostEqual((subset[:, 1:] & subset[:, :-1]).mean(),
                                       (rate/100)**2, delta=.01)

    def test_shared_fault_cannot_be_distinguished_from_a_flip(self):
        d = make(777, 302, 'tiny', True, 'test')
        fault = np.flatnonzero(d['family'] == 4)
        flipped = d['twin'][fault]
        self.assertTrue((flipped >= 0).all())
        np.testing.assert_array_equal(d['twin'][flipped], fault)
        np.testing.assert_array_equal(d['family'][flipped], 1)
        for key in ('prior', 'noise', 'observed'):
            np.testing.assert_array_equal(d[key][fault], d[key][flipped])
        np.testing.assert_array_equal(d['clean'][fault], 1-d['clean'][flipped])
        np.testing.assert_array_equal(d['clean'][fault], d['prior'][fault])

    def test_determinism_and_invalid_settings(self):
        d = make(779, 31, 'tiny')
        replay = make(779, 31, 'tiny')
        for key in d:
            if isinstance(d[key], np.ndarray):
                np.testing.assert_array_equal(d[key], replay[key])
            else:
                self.assertEqual(d[key], replay[key])
        self.assertNotEqual(d['words'], make(779, 31, 'tiny', split='dev')['words'])
        self.assertNotEqual(d['words'], make(778, 31, 'tiny')['words'])
        self.assertEqual(make(777, 1, 'tiny')['prior'].shape, (1, 192))
        for args in (dict(n=0), dict(n=4, size='unknown'), dict(n=4, split='unknown')):
            with self.assertRaises(ValueError):
                make(777, **args)


if __name__ == '__main__':
    unittest.main()
