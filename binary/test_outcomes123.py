"""Unit tests for the paired intervention, integer gate and protected interface."""
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import fork123 as gate
import scope_outcomes as study
import train123 as train


class Gate(TestCase):
    def test_one_hit_outweighs_every_partial_gain(self):
        n = gate.CELLS
        self.assertGreater(gate.reward(1, 0), gate.reward(n, 1))
        self.assertEqual(gate.reward(1, 0), -gate.reward(0, 1))
        self.assertEqual(gate.reward(80, 80), 0)
        with self.assertRaises(ValueError):
            gate.reward(n+1, 10)

    def test_exact_fit_ridge_and_rounding(self):
        x = (8,)+(0,)*(len(gate.NAMES)-1)
        fit = gate.fit([(x, 30), (x, 6)])
        self.assertEqual(fit[0], 192)  # 256*8*36/(256+2*64)
        self.assertEqual(gate.value(fit, x), 8*192)
        self.assertFalse(any(fit[1:]))
        self.assertEqual(gate.fit([(x, -30), (x, 30)]), [0]*len(x))
        with self.assertRaises(ValueError):
            gate.fit([((17,)+x[1:], 2)])

    def test_bonus_and_bounds(self):
        self.assertEqual(gate.bonus(np.arange(16))[:8].tolist(), [0, 8, 1, 9, 2, 10, 3, 11])
        self.assertEqual([j for j in range(33) if gate.disputed(j, 32-j)], list(range(4, 20)))
        self.assertFalse(gate.disputed(8, 0))
        rng = np.random.default_rng(123)
        for _ in range(32):
            values = rng.integers(0, 5, size=(16, 8))
            parents = rng.permutation(8).repeat(2)
            x = gate.features(7, 17, values, parents)
            self.assertEqual(len(x), len(gate.NAMES))
            self.assertTrue(all(type(a) is int and abs(a) <= 16 for a in x))
            self.assertEqual(x, gate.features(7, 17, values**3, parents))

    def test_wait_value_and_zero_option(self):
        rows = [[0, 0, step, [v]] for step in range(4, 8) for v in (-8, 8)]
        self.assertEqual(gate.schedule(rows, [1], 8), [7, 6, 4, 0])
        with self.assertRaises(ValueError):
            gate.schedule(rows, [1], 16)

    def test_warning_compares_the_same_goals_and_handles_ties(self):
        scores = [dict(reached=bool(j % 2), confidence=dict(margin=0, outcome=j % 2))
                  for j in range(12)]
        self.assertFalse(study._warning(scores[:8])['enough'])
        r = study._warning(scores)
        self.assertEqual(r['auc'], dict(margin=.5, outcome=1.))
        self.assertTrue(r['paired']['supported'])

    def test_provenance_and_weight_range(self):
        raw = json.loads(study.MODEL.read_bytes())
        self.assertEqual(raw['pairs'], 16*raw['goals'])
        self.assertEqual(raw['excluded'], ['shuffled', 'merged'])
        self.assertEqual(set(raw['sources']), {'121-disagreement', '122-retain'})
        self.assertLessEqual(sum(abs(w)*16 for w in study.load_model()['outcome']), 2**63-1)
        for k, v in [('sources', {}), ('weights', [2**31]*16), ('weights', [1.]*16)]:
            with patch.object(study, 'MODEL') as path:
                path.read_bytes.return_value = json.dumps(dict(raw, **{k: v})).encode()
                with self.assertRaises(ValueError):
                    study.load_model()


class Comparisons(TestCase):
    @classmethod
    def setUpClass(cls):
        prev = study.previous
        cls.graph = prev.design.frozen()
        w = json.loads((study.base.MODEL.parent/'summary.json').read_bytes())['result']['worlds'][0]
        seed = w['seed']
        src, truth, field = prev._setting(seed, w['group'])
        cls.routes = train.retention122._calibrate(cls.graph, w, src, truth, field)
        cls.start = prev.patches._scenes(seed, 122101, 1)[0]
        t = w['tasks'][1]
        cls.goal = study.old.horizons._execute(cls.start, truth, field, t['requested'], 16)
        cls.model = study.load_model()
        cls.planner = study.Planner(cls.graph, cls.routes, cls.start, cls.model)
        cls.joint = cls.planner.plan(cls.goal, 16)
        cls.saved = t['scores']

    def test_controls_match_published_decisions(self):
        for k in ('log', 'floor', 'learned'):
            p = self.joint[k]
            self.assertEqual(p.orders, self.saved[k]['orders'])
            self.assertEqual(sha256(p.prediction).hexdigest(), self.saved[k]['prediction'])

    def test_single_policy_and_detached_planner(self):
        for k, p in self.joint.items():
            model = None if k == 'log' else self.model
            alone = study.Planner(self.graph, self.routes, self.start, model).plan(self.goal, 16, [k])[k]
            self.assertTrue(train.retention122._same_plan(p, alone))
            self.assertEqual((p.orders, p.log_orders), (alone.orders, alone.log_orders))
            self.assertFalse(p.prediction.flags.writeable)

    def test_gate_extremes(self):
        for intercept in (1, 0, -1):
            model = dict(outcome=(intercept,)+(0,)*(len(gate.NAMES)-1), cutoffs={16: (0,)*12})
            p = study.Planner(self.graph, self.routes, self.start, model)
            plan = p.plan(self.goal, 16, ['outcome'])['outcome']
            changes = [j for j, (a, b) in enumerate(zip(plan.orders, plan.log_orders), 1) if a != b]
            self.assertEqual(changes, [4] if intercept > 0 else [])
        with self.assertRaises(ValueError):
            self.planner.plan(self.goal, 16, ['typo'])

    def test_training_matches_single_change_in_planner(self):
        # Restrict the treatment to exactly one decision on the same parents.
        with patch.object(gate, 'disputed', side_effect=lambda t, left: t == 5):
            word, prediction, orders, forks = train._pairs(self.planner, self.goal, 16)
            changed = self.planner.plan(self.goal, 16, ['fixed'])['fixed']
        original = self.joint['log']
        self.assertEqual((word, orders), (original.word, original.orders))
        np.testing.assert_array_equal(prediction, original.prediction)
        self.assertEqual(len(forks), 1)
        step, x, alternative, forecast = forks[0]
        self.assertEqual((step, alternative), (5, changed.word))
        np.testing.assert_array_equal(forecast, changed.prediction)

    def test_sequential_gate_preserves_hit_and_compares_errors(self):
        baseline = self.joint['log']
        attempt = self.joint['outcome']
        with patch.object(self.planner, 'plan', return_value=self.joint) as call:
            self.assertEqual(self.planner.protected(baseline.prediction, 16), (baseline, 1))
            self.assertEqual(call.call_count, 1)
            goal = self.goal.copy()
            goal.flat[0] = 255
            p, count = self.planner.protected(goal, 16)
            self.assertEqual((call.call_count, count), (3, 2))
            self.assertIs(p, attempt if study.base.select(baseline, attempt, goal) else baseline)
            self.assertEqual(call.call_args.args[-1], ['outcome'])
