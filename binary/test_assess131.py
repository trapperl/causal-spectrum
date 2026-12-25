"""131. Exact paired decisions, diagnostics and input validation."""
import json
from unittest import TestCase

import numpy as np

import assess131 as a


def batch(n):
    shape = (n, len(a.ARMS))
    errors = np.full(shape, 12, dtype=np.uint16)
    errors[:, 0] = 4
    errors[:, -1] = 6
    same = np.zeros(shape, bool)
    same[:, [0, 6]] = True
    return dict(errors=errors, last=np.zeros(shape, int), first=np.zeros(shape, int),
                link_errors=np.ones(shape, int), new_links=np.full(shape, 144),
                command=np.ones(shape, bool), same_board=same, same_129=np.zeros(n, bool),
                global_pair=np.arange(n) % 2 == 0)


class Assessment(TestCase):
    def test_world_pairs_and_diagnostics(self):
        x = batch(4)
        x['errors'][:, 0] = [0, 8, 2, 8]
        x['errors'][:, 1] = [4, 2, 2, 12]
        x['link_errors'][0, 0] = 0
        x['first'][1:3, 0] = 2
        x['same_129'][0] = True
        r = a.summarize([x], 4)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r['same_129'], 1)
        self.assertEqual(r['totals']['hybrid']['first_miss'], 2)
        self.assertEqual(r['totals']['hybrid']['path'], 1)
        self.assertEqual(r['means']['hybrid']['links'], 1-3/(4*a.LINKS))
        self.assertEqual(r['totals']['neural_board_table']['same_board'], 4)
        self.assertEqual(r['groups']['global']['totals']['hybrid']['exact_map'], 1)
        self.assertEqual(r['groups']['regional']['paired']['variance']['gain'], -1)
        self.assertEqual(r['vertical_only']['gain'], 6)
        self.assertEqual(r['crossed']['interaction']['gain'], 7.5)
        x['errors'][:, 6] = 10
        y = a.summarize([x], 4)['crossed']
        self.assertEqual(y['placement_with_table']['gain'], 2)
        self.assertEqual(y['interaction']['gain'], 5.5)
        self.assertEqual(y['completion_on_table']['gain'], 0)
        p = r['paired']['variance']
        self.assertEqual([p[k] for k in ('total', 'squares', 'wins', 'ties', 'losses')],
                         [2, 68, 2, 1, 1])
        self.assertAlmostEqual(p['se'], np.std([4, -6, 0, 4], ddof=1)/2)
        self.assertEqual(p['relative'], .1)
        self.assertFalse(p['supported'])

    def test_exact_threshold_and_zero_control(self):
        x = batch(2)
        x['errors'][:, 1] = [6, 10]  # differences of 2 and 6, gain exactly two SE
        x['errors'][:, 2] = 0
        r = a.summarize([x], 2)
        self.assertFalse(r['paired']['variance']['supported'])
        self.assertTrue(r['paired']['learned']['adverse'])
        self.assertIsNone(r['paired']['learned']['relative'])
        self.assertNotIn('paired', r['groups']['global'])
        x['global_pair'][:] = False
        self.assertNotIn('global', a.summarize([x], 2)['groups'])

    def test_all_primary_comparisons(self):
        x = batch(a.BATCH)
        x['errors'][:, 0] = 398
        x['errors'][:, 1:5] = 400
        n = a.BATCH*a.BATCHES
        row = a.summarize([x]*a.BATCHES, n)
        results = dict.fromkeys(a.FINAL, row)
        d = a.decision(results)
        self.assertTrue(d['passed'])
        self.assertFalse(d['one_percent'])
        self.assertTrue(d['vertical_only'])
        x['errors'][:, a.ARMS.index('table')] = 398
        results['transfer'] = a.summarize([x]*a.BATCHES, n)
        self.assertFalse(a.decision(results)['passed'])
        with self.assertRaises(ValueError):
            a.decision(dict(familiar=row))
        with self.assertRaises(ValueError):
            a.decision(dict.fromkeys(a.FINAL, a.summarize([x], a.BATCH)))

    def test_reject_impossible_rows(self):
        for key, val in [('errors', -np.ones((4, len(a.ARMS)), int)),
                         ('same_board', np.zeros((4, len(a.ARMS)), bool)),
                         ('new_links', batch(4)['new_links']-1),
                         ('last', batch(4)['last']+10),
                         ('link_errors', batch(4)['link_errors']+a.LINKS),
                         ('first', np.zeros((4, 1), int)),
                         ('command', np.zeros_like(batch(4)['command'])),
                         ('same_129', np.zeros(3, bool)), ('extra', np.zeros(4))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                a.summarize([dict(batch(4), **{key: val})], 4)
        with self.assertRaises(ValueError):
            a.summarize([batch(4)], 8)
