"""118 integration checks on development worlds only."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import replay118
import scope_pair as study


class Pair(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = study.design.frozen()
        cls.seed = 15400118
        cls.example = study._trial(cls.seed, 'coupled', cls.graph)

    def test_prior_is_frozen_117(self):
        for i, group in ((0, 'coupled'), (1, 'shuffled'), (4, 'separated'), (5, 'ordinary')):
            seed = self.seed+i
            w = self.example if not i else study._trial(seed, group, self.graph)
            old = study.previous._trial(seed, group, self.graph)
            j = study.METHODS.index('prior')
            for k in ('inputs', 'truth'):
                self.assertEqual(w[k], old[k])
            for k in ('counts', 'mistakes', 'errors'):
                self.assertEqual(w[k][j], old[k][0])
            before = [p for p in (old['first'], old['probes']['planned']) if p]
            self.assertEqual([p['xy'] for p in w['arms']['prior']['panels']],
                             [p['xy'] for p in before])
            self.assertEqual(w['arms']['prior']['open'], old['open']['planned'])

    def test_lock_joint_and_shuffled_plans_before_observation(self):
        truth, target = study._setting(self.seed, 'coupled')
        data = study.prior._calibrate(self.seed, 'coupled', self.graph, truth, target)
        marks = []
        original = study.coloring.forecast
        def lock(*args):
            marks.append('predict')
            return original(*args)
        def observe(bit, x):
            marks.append('response')
            return study.world.step(x, target, truth[bit])
        with patch.object(study.coloring, 'forecast', side_effect=lock):
            _, info = study._learn(*data[:3], data[-1], np.random.default_rng(0), observe)
        self.assertEqual(marks[:4], ['predict']*3+['response'])
        pair = info['arms']['joint']
        self.assertEqual(pair, {k: v for k, v in self.example['arms']['joint'].items()
                                if k not in ('false', 'replay')})
        self.assertEqual(pair['predicted'][-1], [0, 0])
        self.assertEqual(sum(study._cost(pair)), info['initial']['bits'])

    def test_signed_calibration_before_first_probe(self):
        # The 117 counterexample. Four origins constitute one free group.
        graph = self.graph
        seed = 21700032
        w = study._trial(seed, 'double', graph)
        self.assertEqual(w['initial']['sites'], 779)
        self.assertEqual(w['initial']['bits'], 776)
        self.assertEqual(study._cost(w['arms']['joint']), [776])
        self.assertEqual(study._cost(w['arms']['prior']), [779])
        self.assertEqual(study._cost(w['arms']['early']), [776])
        self.assertEqual(w['errors'][0], [0, 0])
        self.assertEqual(replay118._world(seed, w, study.METHODS)['multiple'], 1)

    def test_replay_rejects_overstated_rank(self):
        w = self.example
        row = replay118._world(self.seed, w, study.METHODS)
        self.assertEqual(row['arms']['joint']['minimal'], 1)
        with patch.dict(w['arms']['joint'], predicted=[[0, 0], [0, 0]]):
            with self.assertRaises(ValueError):
                replay118._world(self.seed, w, study.METHODS)

    def test_abstention_keeps_all_predictions(self):
        with patch.object(study, '_eligible', return_value=False):
            w = study._trial(self.seed+5, 'ordinary', self.graph)
        self.assertEqual(w['status'], 'unsupported')
        self.assertTrue(all(a['bits'] is None and a['sites'] == 2304 for a in w['arms'].values()))
        self.assertEqual(len(w['errors']), len(study.METHODS))

