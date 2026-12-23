"""Check row-level calibration, matched controls, scoring and replay."""
import json
from pathlib import Path
import unittest

import numpy as np

from bound_bank import library
import row_experiment as experiment
import row_policy as policy
from row_search import trace
from trust_world import make


def sample(n=2):
    w = make(998420, n, 'test')
    public = {k: v for k, v in w.items() if k != 'truth'}
    h = trace(public)
    h['geometry'] = policy.geometry(public, h)
    return w, public, h


class PolicyTests(unittest.TestCase):
    def test_conditional_kernel_matches_direct_intersections(self):
        bank = library()[0]
        kernel = policy.context_kernel()
        self.assertFalse(kernel.flags.writeable)
        for r, v in [(0, 0), (17, 3), (44, 1), (63, 0)]:
            support = bank[bank[:, r] == v]
            observed = kernel[4*r+v].reshape(64, 4)
            if len(support):
                expected = (support[:, :, None] == np.arange(4)).sum(axis=0)
                expected = (expected*policy.SCALE+len(support)//2)//len(support)
                np.testing.assert_array_equal(observed, expected)
                self.assertEqual(observed[r, v], policy.SCALE)
            else:
                self.assertTrue((observed == policy.SCALE//4).all())

    def test_prefix_is_blind_to_future_and_hidden_labels(self):
        w, public, h = sample()
        model = policy.fit_risk(h, experiment.errors(h, w['truth']))
        before = policy.predict_risk(h, model)
        idx = np.arange(len(w['truth']))[:, None]
        keep = np.zeros_like(public['available'])
        keep[idx, public['demos']] = True
        keep[idx, h['picks'][:, :2]] = True
        y = public['observed']
        y[~keep] = (y[~keep]+1) % 4
        y[~public['available']] = 255
        other = trace(public)
        other['geometry'] = policy.geometry(public, other)
        np.testing.assert_array_equal(h['geometry'][:, :3], other['geometry'][:, :3])
        np.testing.assert_array_equal(before[:, :3], policy.predict_risk(other, model)[:, :3])

    def test_uniform_features_do_not_import_other_prefix_labels(self):
        _, _, h = sample()
        errors = np.zeros_like(h['pred'], bool)
        errors[:, 1:] = True
        risk = policy.predict_risk(h, policy.fit_risk(h, errors))
        self.assertTrue((risk[:, 0] < 3000).all())
        self.assertTrue((risk[:, 1:] > 3000).all())
        with self.assertRaises(ValueError):
            policy.predict_risk(h, policy.fit_risk(h, errors), False)

    def test_row_threshold_including_ties_and_jensen_bound(self):
        risk = np.array([[[3000]*16, [0]*8+[6000]*8, [3001]*16]])
        individual = policy.accept(risk)
        whole = policy.accept(risk, True)
        self.assertEqual(individual.sum(axis=2).tolist(), [[16, 8, 0]])
        self.assertEqual(whole.sum(axis=2).tolist(), [[16, 16, 0]])
        def expected(mask):
            return np.where(mask, risk, 3000).sum(axis=2)
        self.assertTrue((expected(individual) <= expected(whole)).all())
        self.assertLess(expected(individual)[0, 1], expected(whole)[0, 1])

    def test_bellman_waits_and_charges_every_question(self):
        states = np.zeros((8, 9), np.int64)
        losses = np.full_like(states, 16*30)
        losses[:, 3:] = 0
        p = policy.fit_stop(states, losses)
        self.assertTrue((policy.decide(p, states) == 3).all())
        losses[:, 3:] = 16*27  # indifferent at the initial decision
        p = policy.fit_stop(states, losses)
        self.assertTrue((policy.decide(p, states) == 0).all())
        with self.assertRaises(ValueError):
            policy.decide(np.ones_like(p), states)

    def test_control_masks_and_distinct_stopping_rules(self):
        w, public, h = sample()
        wrong = experiment.errors(h, w['truth'])
        models = dict(local=policy.fit_risk(h, wrong),
                      no_geometry=policy.fit_risk(h, wrong, False))
        policies, budgets = policy.develop(h, models, wrong)
        priorities = np.tile(np.arange(16), (len(w['truth']), 1))
        actions = policy.actions(h, models, policies, budgets, priorities)
        self.assertEqual(set(experiment.METHODS), set(actions))
        t, mask = actions['local']
        other, random = actions['random']
        np.testing.assert_array_equal(t, other)
        np.testing.assert_array_equal(mask.sum(axis=1), random.sum(axis=1))
        self.assertTrue((np.isin(actions['whole'][1].sum(axis=1), [0, 16])).all())
        self.assertTrue(actions['always'][1].all())
        self.assertFalse(actions['decline'][1].any())
        self.assertFalse(actions['decline'][0].any())

    def test_fixed_budget_and_cost_scale(self):
        mask = np.ones((4, 9, 16), bool)
        wrong = np.zeros_like(mask)
        wrong[:, :2, :1] = True
        self.assertEqual(policy.fixed(mask, wrong), 2)
        mask[:] = False
        self.assertEqual(policy.fixed(mask, wrong), 0)
        self.assertTrue((policy.cost16(mask, wrong) == 480).all())


class EvaluationTests(unittest.TestCase):
    def test_expected_whole_errors_weight_ties_uniformly(self):
        risk = np.repeat(np.array([[5], [2], [5], [9]]), 16, axis=1)
        misses = np.array([6, 1, 8, 12])
        for k, expected in [(0, 0), (8, .5), (16, 1), (24, 4.5),
                            (32, 8), (48, 15), (64, 27)]:
            num, den = experiment.matched_whole(risk, k, misses)
            self.assertEqual(num/den, expected)

    def test_invisible_exception_defeats_exact_but_not_partial_audit(self):
        w, _, h = sample()
        stop = np.zeros(20, np.int64)
        mask = np.ones((20, 16), bool)
        truth = w['truth'].copy()
        truth[:2] = library()[0][h['winner'][:2, 0]]
        target = h['hidden'][0, 0]
        truth[0, target] = (int(truth[0, target])+1) % 4
        actions = dict.fromkeys(experiment.METHODS, (stop, mask))
        def score():
            return experiment.evaluate(h, actions, np.zeros_like(h['pred']), truth, 2)
        all_scores, twin, stats = score()
        k = all_scores['known']['local']
        self.assertEqual((k['loss16'], k['exact'], k['formula_loss']), (100, 1, 100))
        mask[0, 0] = False
        k = score()[0]['known']['local']
        self.assertEqual((k['loss16'], k['full'], k['partial'], k['formula_loss']),
                         (30, 1, 1, 30))
        mask[12, 0] = False
        with self.assertRaisesRegex(AssertionError, 'different actions'):
            score()

    def test_reference_totals_and_twin_bound(self):
        rec, _ = experiment.block(999800, 4)
        expected = Path(__file__).with_name('row-results')/'cpu.json'
        ref = json.loads(expected.read_text())
        self.assertEqual(experiment.fingerprint(rec), ref['digest'])
        self.assertEqual(rec['comparisons'], 56112)
        self.assertEqual(len(rec['scores']), len(experiment.COLUMNS))
        for method, v in rec['totals']['all'].items():
            self.assertEqual(v['correct']+v['wrong'], v['answered'])
            self.assertEqual(v['answered']+v['declined'], 16*v['n'])
            self.assertEqual(v['partial']+v['full']+v['empty'], v['n'])
            self.assertEqual(v['loss16'], 100*v['wrong']+30*v['declined']+16*v['questions'])
            self.assertEqual(v['formula_loss'], 100*(v['full']-v['exact']) +
                             30*(v['n']-v['full'])+v['questions'])
            twin = rec['twin_stats'][method]['differ']
            self.assertGreaterEqual(2*twin['wrong'], twin['answered'])
        self.assertEqual(sum(v['n'] for v in rec['calibration'].values()), 40*16)

    def test_block_uncertainty_and_checkpoint_roundtrip(self):
        p = experiment.blank()
        self.assertEqual(experiment.summarize(p)['completed'], 0)
        gains = []
        for base in (998500, 998600):
            rec, _ = experiment.block(base, 2)
            methods = rec['totals']['all']
            gains.append((methods['whole']['loss16']-methods['local']['loss16'])/(16*20))
            experiment.accumulate(p, json.loads(json.dumps(rec)))
        s = experiment.summarize(p)
        stat = s['paired']['all/local-whole']['cost']
        self.assertAlmostEqual(stat['gain'], sum(gains)/2, places=7)
        self.assertAlmostEqual(stat['se'], abs(gains[0]-gains[1])/2, places=7)
        self.assertEqual(s['rates']['all']['decline']['cost'], 30)
        self.assertIsNone(s['rates']['all']['decline']['answered_accuracy'])
        self.assertEqual(s['matched']['whole']['answered'], s['totals']['all']['local']['answered'])
        json.dumps(s, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
