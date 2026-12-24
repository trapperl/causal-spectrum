"""Synthetic completions of the ambiguous 124 calibration, no planner tuning."""
import json
from unittest import TestCase

import numpy as np

import alignment124 as check


class Alignment(TestCase):
    @classmethod
    def setUpClass(cls):
        seed = 22400028
        prev = check.prev
        src, truth, field = prev._setting(seed, 'double')
        cls.graph = prev.design.frozen()
        cls.input = prev._calibrate(seed, 'double', cls.graph, src, truth, field)[:3]
        cls.masks, _ = check.solver.solve(*cls.input)
        cls.orders, cls.anchor, _, cls.boards, _ = check.proposals(cls.masks, cls.input[1])

    def test_conditional_bounds_and_design(self):
        proof = check.certificate(self.graph, *self.input, self.masks, self.orders)
        self.assertEqual((proof['free'], proof['log2_maps']), (1440, 1441))
        self.assertEqual(proof['internal_triples'], [763, 814])
        self.assertEqual(len(self.boards), proof['min_boards'])
        self.assertEqual(sum(x.sum() for x in self.boards), proof['min_grains'])
        self.assertTrue((self.boards[0]+self.boards[1] <= 1).all())

    def test_both_alignments_and_new_label_assignments(self):
        a, b = self.masks
        views, shifts, _ = self.input
        for order in self.orders:
            supported = a & b[list(order)]
            free = supported.sum(0) == 2
            for seed in (1, 2, 3):
                ids = supported.argmax(0)
                ids[free] = np.random.default_rng(seed).integers(2, size=free.sum())
                pairs = (ids, np.array(order)[ids])
                routes = np.stack([check.solver.addresses(shifts[i])[labels, np.arange(len(ids))]
                                   for i, labels in enumerate(pairs)])
                for i, v in enumerate(views):
                    np.testing.assert_array_equal(check.prev.design.predict(self.graph, v.x, routes[i], i), v.y)
                def observe(bit, board):
                    return check.prev.design.predict(self.graph, board, routes[bit], bit)
                recovered, details = check.recover(self.graph, *self.input, observe)
                self.assertEqual(details['alignment'], order)
                np.testing.assert_array_equal(routes, recovered)

    def test_missing_witness_and_impossible_response(self):
        a, b = self.masks
        b = b.copy()
        b[:2, a.sum(0) == 2] = True
        with self.assertRaisesRegex(ValueError, 'witness'):
            check.proposals([a, b], self.input[1])
        with self.assertRaises(ValueError):
            check.recover(self.graph, *self.input, lambda bit, x: np.zeros_like(x))

    def test_archived_diagnostic(self):
        saved = json.loads((check.study.MODEL.parent/'alignment.json').read_bytes())
        result = json.loads(check.shared_run.encode(check.run()))
        self.assertEqual(result, saved)
        self.assertEqual(result['wrong_before'], [725, 735])
        self.assertEqual(result['wrong_after'], [0, 0])
        self.assertTrue(all(r['paid'] == 1 and not r['error']['log'] for r in result['plans']))
