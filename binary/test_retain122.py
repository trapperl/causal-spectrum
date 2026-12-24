"""Training, separation of policies, gate and warning controls on development cases."""
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import scope_retain as study
import warning122


class Training(TestCase):
    def test_fixed_example_split(self):
        model = json.loads(study.MODEL.read_bytes())
        self.assertEqual(model['excluded'], ['shuffled', 'merged'])
        self.assertNotIn(32, model['depths'])
        arms = model['arms']
        self.assertEqual(arms['learned']['rows'], 16*80*(12+20*5))
        self.assertEqual(model['discarded'], arms['kept']['rows'])
        self.assertEqual(arms['learned']['positives']-arms['kept']['positives'],
                         model['discarded_positive'])
        self.assertEqual(model['no_match']+arms['learned']['positives'], 8960)

    def test_fit_and_drop_history(self):
        r = study.rank
        x = np.zeros((32, len(r.NAMES)))
        left = np.full(32, 12)
        x[::2, -1] = 1.
        labels = x[:, -1].copy()
        for use in (True, False):
            model = r.fit(x, left, labels, temporal=use)
            v = r.loss(model, x, left)
            self.assertEqual(v[0] < v[1], use)
        with self.assertRaises(ValueError):
            r.fit(x, left, labels, weights=-np.ones(32))
        with self.assertRaises(ValueError):
            r.fit(x, left, np.zeros(32))

    def test_equal_scores_have_equal_features(self):
        x, hist = study.rank.features(np.ones((16, 8)), np.zeros((16, 4)))
        self.assertTrue((x == 0).all())
        self.assertTrue((hist == 0).all())

    def test_warning_direction_and_ties(self):
        scores = [dict(reached=bool(i % 2), confidence=dict(learned=i % 2, margin=0,
                       local=(1-i % 2), kept=1)) for i in range(20)]
        r = warning122.compare(scores)
        self.assertEqual(r['auc'], dict(learned=1., margin=.5, local=0., kept=.5))
        self.assertTrue(r['transfer'])
        self.assertFalse(warning122.compare(scores[:4])['enough'])


class Planner(TestCase):
    @classmethod
    def setUpClass(cls):
        prev = study.previous
        cls.graph = prev.design.frozen()
        seed, group = 15400122, 'paired'
        src, truth, field = prev._setting(seed, group)
        c = prev._calibrate(seed, group, cls.graph, src, truth, field)
        routes = prev._models(cls.graph, c, lambda b, x: prev.world.step(x, field, truth[b]))[0]
        cls.routes = routes['safe']
        cls.start = prev.patches._scenes(seed, 122101, 1)[0]
        cls.goal = study.old.horizons._execute(cls.start, truth, field, 0x6855, 16)
        cls.model = study.load_model()
        cls.planner = study.Planner(cls.graph, cls.routes, cls.start, cls.model)
        cls.joint = cls.planner.plan(cls.goal, 16)

    def test_legacy_log_needs_no_artifact(self):
        detached = study.Planner(self.graph, self.routes, self.start, None)
        ref = study.old.Planner(self.graph, self.routes, self.start).plan(self.goal, 16, ['log'])['log']
        for p in (detached.plan(self.goal, 16, ['log'])['log'], self.joint['log']):
            self.assertEqual((p.word, p.kept, p.work), (ref.word, ref.kept, ref.work))
            np.testing.assert_array_equal(p.prediction, ref.prediction)

    def test_sharing_does_not_transfer_survivors(self):
        for k, p in self.joint.items():
            solo = self.planner.plan(self.goal, 16, [k])[k]
            self.assertEqual((p.kept, p.orders, p.log_orders),
                             (solo.kept, solo.orders, solo.log_orders))
            self.assertEqual(p.orders[-1], p.log_orders[-1])
            self.assertFalse(p.prediction.flags.writeable)

    def test_protected_interface_skips_exact_first_choice(self):
        goal = self.joint['log'].prediction
        with patch.object(self.planner, 'plan', return_value=self.joint) as run:
            result, passes = self.planner.protected(goal, 16)
        self.assertIs(result, self.joint['log'])
        self.assertEqual((passes, run.call_count), (1, 1))

    def test_protected_miss_charges_second_pass_and_never_uses_truth(self):
        goal = np.ones_like(self.goal)
        with patch.object(self.planner, 'plan', return_value=self.joint) as run:
            result, passes = self.planner.protected(goal, 16)
        self.assertEqual((passes, run.call_count), (2, 2))
        self.assertLessEqual((result.prediction != goal).sum(),
                             (self.joint['log'].prediction != goal).sum())
        self.assertFalse(study.select(result, result, goal))

    def test_read_only_warning(self):
        word = 0xFF00FF
        goal = self.start.copy()
        for bit in reversed(range(32)):
            cmd = word >> bit & 1
            goal = study.previous.design.predict(self.graph, goal, self.routes[cmd], cmd)
        detached = study.Planner(self.graph, self.routes, self.start, None)
        ref = detached.plan(goal, 32, ['log'])['log']
        live = self.planner.plan(goal, 32, ['log'])['log']
        self.assertEqual(ref.kept, live.kept)
        self.assertEqual(set(live.confidence), set(warning122.SIGNALS))
        self.assertFalse(ref.confidence)
        self.assertEqual(sha256(ref.prediction).digest(), sha256(live.prediction).digest())
