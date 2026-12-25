"""136. Hand examples for switch benefits, budget arithmetic and all eight hurdles."""
from unittest import TestCase

import numpy as np

import assess136 as a


class Checks(TestCase):
    def test_regret_recovery_and_costly_errors(self):
        original = np.array([2, 8, 0, 4, 6])
        fallback = np.array([6, 2, 0, 4, 14])
        change = np.array([1, 1, 0, 1, 0], bool)
        predicted = np.where(change, original, fallback)
        y = np.stack([original, fallback, fallback, original, predicted,
                      fallback, predicted, fallback], axis=1)
        row = dict(errors=y, links=y, change=change)
        for name in ('unlocked', 'eligible', 'cluster', 'distinct', 'ask'):
            row[name] = np.zeros(len(y), bool)
        r = a._summary(row)
        self.assertEqual(r['avoidable'], 12)
        self.assertEqual(r['remaining'], 14)
        self.assertEqual(r['catches'], dict(available=2, caught=1, harmful=1,
                                            neutral=1, errors_saved=4, errors_added=6))
        self.assertEqual(r['vs']['fallback']['total'], -2)

    def test_budget_cohorts(self):
        rows = []
        for i in range(4):
            f = np.zeros(32, np.int64)
            b = np.arange(32)*2+i*2
            use = np.arange(32) >= 8
            y = np.column_stack([f, f, f, b, f, f, f, np.where(use, f, b)])
            rows.append(dict(errors=y, links=y, exact=y == 0, ask=use, codes=f, digest=b'',
                             predictions=np.zeros((32, 3), int),
                             **{k: f.astype(bool) for k in
                                ['eligible', 'unlocked', 'distinct', 'change', 'cluster']}))
        r = a.summarize(rows, 'practice')
        self.assertEqual(r['quota']['cohorts'], 4)
        self.assertEqual(r['quota']['se'], 0)
        self.assertEqual(r['quota']['random_mean'], 8.5)
        self.assertEqual(r['quota']['gain'], 6)
        rows[0]['ask'][:] = False
        with self.assertRaises(ValueError):
            a.summarize(rows, 'practice')

    def test_every_primary_check_required(self):
        def make():
            return {k: dict(worlds=a.world.BATCHES[k]*32,
                            totals=dict(selector=dict(errors=101), fallback=dict(errors=100)),
                            vs=dict(original=dict(supported=True), fallback=dict(supported=True)))
                    for k in a.world.FINAL}
        self.assertTrue(a.decision(make())['passed'])
        for key in a.world.FINAL[:2]:
            for control in ('original', 'fallback'):
                r = make()
                r[key]['vs'][control]['supported'] = False
                self.assertFalse(a.decision(r)['passed'])
        for key in a.world.FINAL[2:]:
            r = make()
            r[key]['totals']['selector']['errors'] += 1
            self.assertFalse(a.decision(r)['passed'])
        with self.assertRaises(ValueError):
            a.decision({})
