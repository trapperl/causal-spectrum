"""Historical regression checks. No new evaluation worlds enter these tests."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import legacy127 as audit


class History(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worlds = audit.source()
        cls.graph = audit.old.design.frozen()
        cls.model = audit.prior.guard.load_model()

    def test_preserve_old_schedule_or_abstention(self):
        with patch.object(audit.schedule127, 'design', side_effect=AssertionError('Extra probe')):
            for row in self.worlds[:5]:
                if row['group'] != 'blind':
                    with self.subTest(group=row['group']):
                        self.assertIsNone(audit._world((row, self.graph, self.model)))

    def test_changed_word_or_history_fails(self):
        row = deepcopy(self.worlds[2])
        row['scores']['designed']['plans']['log']['word'] ^= 1
        with self.assertRaisesRegex(ValueError, 'decisions'):
            audit._world((row, self.graph, self.model))
        row['seen'] = None
        with self.assertRaisesRegex(ValueError, 'calibration'):
            audit._world((row, self.graph, self.model))

    def test_shared_calibration_and_opposite_pairings(self):
        row = self.worlds[3]
        record = audit._world((row, self.graph, self.model))
        self.assertEqual(sum(record['sizes']), record['free']+1)
        a, b = record['original'], record['twin']
        self.assertEqual((a['routes'], a['goal']), (row['truth'], row['goal']))
        self.assertNotEqual(a['replies'], b['replies'])
        self.assertNotEqual(a['orders'], b['orders'])
        self.assertEqual(a['paths']+b['paths'], 4)

    def test_zero_coverage_and_repeated_command_rejected(self):
        w = self.worlds[3]
        seed = w['seed']
        c = audit.prior.layouts.calibrate(seed, 'blind', self.graph,
                                          *audit.prior.layouts.setting(seed, 'blind'))
        q = audit.bridge127.inspect(self.graph, *c[:3])
        x = np.zeros((48, 48), 'u1')
        x.flat[q.sites[0]] = 1
        for panels in [[(0, x), (1, x)], [(0, x), (0, x)]]:
            with self.assertRaisesRegex(ValueError, 'anchor budget'):
                audit._schedule(q, panels)
