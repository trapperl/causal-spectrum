import copy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import replay117
import scope_groups as study


class Groups(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = study.design.frozen()
        cls.seed = 15400117
        cls.trial = study._trial(cls.seed, 'coupled', cls.graph)

    def test_unchanged_116_baseline(self):
        old = study.prior._trial(self.seed, 'coupled', self.graph)
        w = self.trial
        for k in ('truth', 'inputs'):
            self.assertEqual(w[k], old[k])
        j = study.METHODS.index('prior')
        for k in ('counts', 'errors', 'mistakes', 'replay'):
            self.assertEqual(w[k][j], old[k][0])
        for k, v in w['first'].items():
            self.assertEqual(v, old['probes']['planned'][k])
        self.assertEqual(w['open']['prior'], old['open']['planned'])

    def test_rank_and_placement_cost(self):
        row = replay117._world(self.seed, self.trial, study.METHODS)
        winner = row['methods']['planned']
        self.assertEqual(winner['grains'], winner['touched'])
        self.assertEqual(winner['touched'], winner['rank_gain'])
        self.assertEqual(winner['rank_gain'], row['groups']-winner['bits'])
        self.assertEqual(winner['guaranteed'], row['sites']-winner['sites'])
        self.assertGreater(winner['indirect'], 0)
        for name in ('roots', 'margin', 'repeat', 'random'):
            self.assertEqual(winner['grains'], row['methods'][name]['grains'])

    def test_no_second_board_if_first_suffices(self):
        for group in ('ordinary', 'separated'):
            w = study._trial(self.seed+3, group, self.graph)
            self.assertFalse(any(w['probes'].values()))
            self.assertFalse(any(w['sites']))
            self.assertFalse(any(w['mistakes']))

    def test_selection_locked_before_second_observations(self):
        truth, target = study.prior._setting(self.seed, 'coupled')
        views, offsets, pins, actions, baseline = study.prior._calibrate(
            self.seed, 'coupled', self.graph, truth, target)
        events = []
        fn = study.select.plan
        def observe(b, x):
            events.append('observe')
            return study.world.step(x, target, truth[b])
        def choose(*args):
            plans = fn(*args)
            events.append('locked')
            return plans
        with patch.object(study.select, 'plan', side_effect=choose):
            info = study._learn(views, offsets, pins, baseline, np.random.default_rng(9), observe)[2]
        self.assertEqual(events[:3], ['observe', 'locked', 'observe'])
        self.assertEqual(events.count('locked'), 1)
        self.assertEqual(info['probes']['planned'], self.trial['probes']['planned'])
        self.assertEqual(info['first'], self.trial['first'])

    def test_no_forecast_simulator_or_early_scoring(self):
        marks = []
        orig, score = study.stencil.forecast, study.world.score
        def predict(*args):
            with patch.object(study.world, 'step', side_effect=AssertionError):
                p = orig(*args)
            self.assertFalse(p.flags.writeable)
            marks.append('locked')
            return p
        def evaluate(*args):
            marks.append('score')
            return score(*args)
        with patch.object(study.stencil, 'forecast', side_effect=predict), \
                patch.object(study.world, 'score', side_effect=evaluate):
            study._trial(self.seed, 'coupled', self.graph)
        self.assertEqual(marks, ['locked']*len(study.METHODS)+['score'])

    def test_tamper_and_unsupported(self):
        w = copy.deepcopy(self.trial)
        w['probes']['planned']['guarantee'] += 1
        with self.assertRaises(ValueError):
            replay117._world(self.seed, w, study.METHODS)
        with patch.object(study, '_supported', return_value=False):
            w = study._trial(self.seed, 'coupled', self.graph)
        self.assertNotEqual(w['status'], 'ready')
        self.assertFalse(any(w['probes'].values()))
        self.assertTrue(all(v is None for v in w['bits'].values()))
        self.assertEqual(len(set(w['mistakes'])), 1)

