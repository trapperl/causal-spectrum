"""Synthetic potential outcomes only. No generator or fitted models."""
from hashlib import sha256
from unittest import TestCase

import numpy as np

import assess138 as a


def fixture(scale=1):
    x = np.arange(a.N, dtype=np.int64)
    errors = np.column_stack((np.full_like(x, 100), 100-scale*(x+1)))
    near = x[::-1].copy()
    for k in a.QUOTAS:
        near[k-1], near[k] = near[k], near[k-1]
    orders = np.stack([x[::-1], near, x, x, x, x[::-1]])
    use = orders.argsort()[None] < np.array(a.QUOTAS)[:, None, None]
    return dict(errors=errors, use=use, digest=sha256(errors.tobytes()).digest())


def streams(*rows):
    return {s: list(rows) for s in a.FAMILIES+('mixed',)}


class Assessment(TestCase):
    def test_forced_costs_and_perfect(self):
        row = fixture()
        y = row['errors']
        y[:, 0] = 0
        costs, perfect = a.totals([row])
        for i, k in enumerate(a.QUOTAS):
            self.assertEqual(costs[0, i, -1], 4*sum(sorted(y[:, 1])[:k]))
            self.assertEqual(costs[0, i, -2], 4*k*y[:, 1].mean())
            np.testing.assert_array_equal(perfect[0, i], a.N-k)
            for j, mask in enumerate(row['use'][i]):
                self.assertEqual(costs[0, i, j], 4*y[mask, 1].sum())
        r = a.summarize(streams(row, row), pilot=True)
        self.assertEqual(r['within']['perfect']['augmented'], 12*(3*a.N-sum(a.QUOTAS)))

    def test_paired_blocks(self):
        rows = streams(fixture(), fixture(3))
        for name in a.FAMILIES[:3]:
            rows[name].reverse()
        r = a.summarize(rows, pilot=True)
        self.assertIsNone(r['decision'])
        self.assertEqual(r['within']['blocks'], 2)
        within = r['within']['versus']['learned']
        self.assertEqual(within['se'], 0)  # opposite family fluctuations cancel
        mixed = r['streams']['mixed']
        self.assertEqual(mixed['digest'], sha256(b''.join(x['digest'] for x in rows['mixed'])).hexdigest())
        # Ranking the highest k values instead of the lowest saves k*(32-k).
        gain = np.mean([k*(a.N-k) for k in a.QUOTAS])/a.N
        contrast = mixed['pooled']['joint_vs_direct']
        self.assertEqual(contrast['saved'], 2*gain)
        self.assertEqual(contrast['se'], gain)
        self.assertFalse(contrast['clear'])  # exactly two standard errors
        self.assertEqual(contrast, mixed['pooled']['versus']['learned'])
        self.assertEqual(within['saved'], contrast['saved'])
        for k in a.QUOTAS:
            self.assertEqual(r['within_quotas'][str(k)]['versus']['learned']['saved'],
                             2*k*(a.N-k)/a.N)

    def test_adoption_policy(self):
        data = streams(*([fixture()]*128))
        r = a.summarize(data, pilot=False)
        self.assertTrue(r['decision']['passed'])
        self.assertFalse(r['within']['versus']['direct_fit']['one_percent'])
        # A small, certain improvement against learned fails the mixed floor.
        mixed = fixture()
        mixed['use'][:, 2] = mixed['use'][:, 1]
        data['mixed'] = [mixed]*128
        d = a.summarize(data, pilot=False)['decision']
        self.assertFalse(d['passed'])
        self.assertTrue(all(d['checks']['within'].values()))
        self.assertTrue(d['checks']['mixed']['clear_learned'])
        self.assertFalse(d['checks']['mixed']['one_percent_learned'])

    def test_exact_floor_and_zero_baseline(self):
        costs = np.zeros((2, len(a.ARMS)), np.int64)
        costs[:, :3] = (99, 100, 99)
        stats = a.compare(costs, np.zeros((2, len(a.RULES)), np.int64), a.N)['versus']
        self.assertTrue(stats['direct_fit']['one_percent'])
        self.assertFalse(stats['learned']['clear'])
        self.assertIsNone(stats['disagreement']['fraction'])
        self.assertFalse(stats['disagreement']['one_percent'])

    def test_reject_incomplete_and_nonnested(self):
        with self.assertRaises(ValueError):
            a.summarize(streams(fixture(), fixture()), pilot=False)
        row = fixture()
        row['use'][0, 0] = row['use'][0, 2]
        with self.assertRaises(ValueError):
            a.totals([row])
