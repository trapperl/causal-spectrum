"""The timing model, integer fit, matched second decision and public gate."""
from copy import deepcopy
from itertools import combinations
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import scope_guard as study


beam, timing, fit = study.beam, study.timing, study.fit


class Timing(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = json.loads((fit.FOLDER/'training.json').read_bytes())

    def test_recover_model_from_complete_training_grid(self):
        self.assertEqual(study.shared_run.digest(self.training), study.TRAINING)
        self.assertEqual(fit.train(self.training), json.loads(study.MODEL.read_bytes()))
        self.assertTrue(all(w['group'] not in ('shuffled', 'merged') for w in self.training['worlds']))

    def test_reject_incomplete_pairs_or_wrong_world_split(self):
        bad = deepcopy(self.training)
        bad['worlds'][0]['goals'][0]['branches'].pop()
        with self.assertRaises(ValueError):
            fit.train(bad)
        bad['worlds'][0]['group'] = 'merged'
        with self.assertRaises(ValueError):
            fit.train(bad)

    def test_pairwise_identity_and_independent_linear_solve(self):
        w = self.training['worlds'][0]
        direct = np.zeros((16, 18), dtype=np.int64)
        for g in w['goals']:
            rows = [(*timing.features(g['trace'], g['error'], g['depth'], r[0]),
                     *(fit.fork123.reward(g['error'], r[j]) for j in (3, 5)))
                    for r in g['branches']]
            for a, b in combinations(rows, 2):
                delta = np.subtract(a, b)
                direct += np.outer(delta[:16], delta)
        np.testing.assert_array_equal(direct, fit._moments(w))
        all_rows = sum(map(fit._moments, self.training['worlds']))
        normal = all_rows[:, :16]+timing.RIDGE*np.eye(16)
        weights = np.linalg.solve(normal, all_rows[:, 16:])
        for k, beta in zip(fit.TARGETS, weights.T, strict=True):
            self.assertEqual(np.rint(beta*timing.SCALE).tolist(), study.load_model()['weights'][k])

    def test_legal_steps_and_first_tie(self):
        for d, last in zip(study.DEPTHS, (6, 14, 19, 19), strict=True):
            self.assertEqual(beam.steps(d), range(4, last+1))
            trace = [[0, 4]]*(d-1)
            self.assertEqual(timing.choose([0]*16, trace, 500, d), 4)
            for j in (3, last+1):
                with self.assertRaises(ValueError):
                    timing.features(trace, 500, d, j)

    def test_trace_cost_saturation_and_rounding(self):
        log, parents = np.arange(16), np.arange(8).repeat(2)
        for gap, coded in [(0, 0), (.03125, 0), (.09375, 2), (5000., 65535)]:
            loss = np.array([0.]+[gap]*15)
            value = beam.sample(loss, log, parents)
            self.assertEqual(len(value), 3)
            self.assertEqual(beam.decode(value), [[coded, 4]])

    def test_trace_error_and_future_gap_can_matter(self):
        trace = [[64, 5] for _ in range(15)]
        x = timing.features(trace, 320, 16, 6)
        self.assertNotEqual(x, timing.features(trace, 720, 16, 6))
        trace[6][0] = 1
        self.assertNotEqual(x, timing.features(trace, 320, 16, 6))


class Protection(TestCase):
    def test_minimum_loss_under_parent_requirements(self):
        rng = np.random.default_rng(124)
        for _ in range(3):
            parents = rng.permutation(8).repeat(2)
            loss = rng.integers(0, 20, 16)
            log = np.argsort(loss, kind='stable')
            chosen = beam.protect(log, parents)
            self.assertEqual(sorted(chosen), list(range(16)))
            keep = chosen[:8]
            self.assertTrue({1, 3, 5, 7} <= set(parents[keep]))
            feasible = [sum(loss[i] for i in idx) for idx in combinations(range(16), 8)
                        if {1, 3, 5, 7} <= {parents[i] for i in idx}]
            self.assertEqual(loss[keep].sum(), min(feasible))

    def test_tied_child_and_infeasible_parent(self):
        log = np.arange(16)
        parents = np.array([0, 2, 4, 6, 1, 3, 5, 7]).repeat(2)
        self.assertEqual(beam.protect(log, parents)[:8].tolist(), [0, 1, 2, 3, 8, 10, 12, 14])
        with self.assertRaises(ValueError):
            beam.protect(log, np.zeros(16))


class Interface(TestCase):
    @classmethod
    def setUpClass(cls):
        prior = study.prior
        w = json.loads((prior.MODEL.parent/'summary.json').read_bytes())['result']['worlds'][0]
        graph = study.previous.design.frozen()
        src, truth, field = study.previous._setting(w['seed'], w['group'])
        routes = beam.train.retention122._calibrate(graph, w, src, truth, field)
        cls.start = study.previous.patches._scenes(w['seed'], 123101, 1)[0]
        cls.goal = study.old.horizons._execute(cls.start, truth, field, w['tasks'][0]['requested'], 8)
        cls.planner = study.Planner(graph, routes, cls.start, study.load_model())
        cls.plans = cls.planner.plan(cls.goal, 8, force=True)

    def test_first_pass_hit_skips_every_retry(self):
        with patch.object(timing, 'choose', side_effect=AssertionError('Extra retry')):
            plan, cost = self.planner.protected(self.plans['log'].prediction, 8)
        self.assertEqual(cost, 1)
        self.assertEqual(plan.work, self.plans['log'].work)

    def test_retry_uses_only_its_own_children(self):
        for k in study.ARMS:
            other = self.planner.plan(self.goal, 8, [k], force=True)[k]
            self.assertEqual(other.orders, self.plans[k].orders)
            self.assertEqual(other.word, self.plans[k].word)
            self.assertEqual(other.work, self.plans['log'].work)
            self.assertEqual(other.orders[-1], other.log_orders[-1])
        t = self.plans['two'].confidence['step']
        self.assertEqual(self.plans['two'].orders[:t], self.plans['same'].orders[:t])
        self.assertEqual(self.plans['two'].log_orders[t], self.plans['same'].orders[t])

    def test_strict_improvement_only(self):
        log = self.plans['log']
        other = deepcopy(log)
        goal = log.prediction.copy()
        goal.flat[0] = (int(goal.flat[0])+1) % 3
        with patch.object(self.planner, 'plan', return_value={'log': log, 'two': other}):
            self.assertIs(self.planner.protected(goal, 8)[0], log)
            other.prediction = goal
            self.assertIs(self.planner.protected(goal, 8)[0], other)
            self.assertEqual(self.planner.protected(goal, 8)[1], 2)
