"""Practice-only checks. Never draw a final cohort here."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

import allocate137 as a
import assess137 as stats
import run137


class Allocation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = run137.weights()
        cls.args = a.inputs('practice', 0)
        cls.row = a.evaluate(*cls.args, *cls.weights)

    def test_protocol(self):
        self.assertEqual(a.N, 32)
        self.assertEqual(a.QUOTAS, (8, 16, 24))
        self.assertEqual(len(set(a.ROOTS.values())), len(a.ROOTS))
        self.assertFalse(set(a.ROOTS.values()) & set(a.w.ROOTS.values()))
        self.assertEqual(len(a.FAMILIES)*128*32+128*32, sum(a.GROUPS[k]*a.N for k in a.FINAL))
        self.assertEqual(self.row['digest'].hex(),
                         '47c69cbd64e57c38c4ca500c558c4a8c15ab9774397d5517e36caef16c5e52ab')
        self.assertEqual(set(self.args[2]), set(range(6)))

    def test_invalid_draws(self):
        for split, i in [('bad', 0), ('practice', -1), ('stress', 4)]:
            with self.assertRaises(ValueError):
                a.inputs(split, i)

    def test_stress_shapes(self):
        e, _, codes = a.inputs('stress', 0)
        count = (e.labels[..., 0] ^ e.labels[..., 1]).sum((1, 2))
        np.testing.assert_array_equal(np.minimum(count, 576-count), 36)
        self.assertTrue((codes == a.FAMILIES.index('novel')).all())

    def test_reference(self):
        other = a.evaluate(*self.args, *self.weights, reference=True)
        self.assertEqual(self.row['digest'], other['digest'])

    def test_only_public(self):
        e, proxies, codes = self.args
        boards = e.boards.copy()
        boards[:, 4] = ~boards[:, 4]
        changed = replace(e, boards=boards, start=~e.start, commands=1-e.commands)
        other = a.evaluate(changed, proxies, codes[::-1], *self.weights)
        np.testing.assert_array_equal(self.row['use'], other['use'])
        self.assertFalse(np.array_equal(self.row['errors'], other['errors']))

    def test_both_potential_outcomes_match_136(self):
        old = a.study136.evaluate(*self.args, *self.weights)
        np.testing.assert_array_equal(self.row['errors'], old['errors'][:, [3, 2]])
        np.testing.assert_array_equal(self.row['use'][-1, 0], old['ask'])

    def test_ties_and_nested_sets(self):
        scores = np.zeros((2, a.N), np.int64)
        scores[1] = np.arange(-32, 0)
        use, tied = a.allocate(scores)
        for j, k in enumerate(a.QUOTAS):
            np.testing.assert_array_equal(use[j, 0], np.arange(a.N) < k)
            np.testing.assert_array_equal(use[j, 1], np.arange(a.N) >= 32-k)
            np.testing.assert_array_equal(tied[j], [True, False])
        with self.assertRaises(ValueError):
            a.allocate(scores[:, :-1])

    def test_formula_and_budgets(self):
        e, proxies, _ = self.args
        k, x = a.study130.calibration(e)
        cmd, board, _, scores, use, _ = a.plan(k, x, proxies, *self.weights)
        q, direct = a.table130.infer(k, x, self.weights[0])
        placed = a.motion.observed_np(board, cmd)
        t = a.influence133.signals(q >= 2048, *proxies)[2]
        self.assertLessEqual(t.max(), 512)
        u = q*(4096-q)//1024
        for j, mask in enumerate((~k, placed)):
            for i, v in enumerate((u, abs(q-direct), t*u)):
                np.testing.assert_array_equal(scores[1+3*j+i], (mask*v).sum((1, 2, 3)))
        self.assertTrue((use.sum(-1) == np.array(a.QUOTAS)[:, None]).all())

    def test_forced_harm_and_random(self):
        # All extra queries hurt. Even hindsight must pay the exact quota.
        errors = np.stack((np.zeros(32, int), 1+np.arange(32)), axis=1)
        result = stats.costs(errors, self.row['use'])
        for j, k in enumerate(a.QUOTAS):
            self.assertEqual(result[j, -1], 4*sum(range(1, k+1)))
            self.assertEqual(result[j, -2], 4*k*16.5)
            for i, mask in enumerate(self.row['use'][j]):
                self.assertEqual(result[j, i], 4*errors[mask, 1].sum())

    def test_reject_bad_spending(self):
        use = self.row['use'].copy()
        use[0, 0] = False
        with self.assertRaises(ValueError):
            stats.costs(self.row['errors'], use)
        with self.assertRaises(ValueError):
            stats.summarize({}, pilot=False)

    def test_grouped_error_and_se(self):
        x = np.zeros((6, len(stats.ARMS)), np.int64)
        x[:, 1] = np.arange(6)*128
        row = stats.compare(x, 32)
        item = row['versus']['uncertainty']
        self.assertEqual(item['saved'], 2.5)
        self.assertAlmostEqual(item['se'], np.arange(6).std(ddof=1)/6**.5)
        self.assertTrue(item['clear'] and item['one_percent'])
        self.assertFalse(row['versus']['disagreement']['clear'])

    def test_no_verdict_for_pilot(self):
        data = {s: [self.row]*a.GROUPS[s] for s in a.PILOT}
        r = stats.summarize(data, True)
        self.assertIsNone(r['decision'])
        self.assertEqual(r['within']['blocks'], 4)
        for k, v in r['within']['mean'].items():
            self.assertAlmostEqual(v, np.mean([q['mean'][k] for q in r['within_quotas'].values()]))
