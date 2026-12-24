from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import bucket_audit
import scope_buckets as b


class Buckets(TestCase):
    def test_three_when_possible(self):
        for offsets in (((1, -1), (1, 0), (1, 1)), ((1, 0), (0, 1), (-1, 0))):
            spec = b.plan(offsets)
            self.assertEqual(spec[:2], (3, 3))
            self.assertTrue((b.panels(spec).sum((1, 2)) == 768).all())

    def test_entire_hard_subset_on_actual_torus(self):
        cases = b.hard_cases(15400113)
        self.assertEqual(len(set(map(frozenset, cases))), 312)
        for offsets in cases:
            spec = b.plan(offsets)
            self.assertEqual(spec[:2], (4, 48))
            self.assertEqual(b.plan(offsets[::-1]), spec)
            self.assertEqual(b.design.design(offsets)[0], 16)
            x = b.panels(spec)
            self.assertTrue((x.sum((1, 2)) == 576).all())
            self.assertTrue((x.sum(0) == 1).all())
            incoming = sum(np.roll(x, d, axis=(1, 2)) for d in offsets)
            self.assertEqual(incoming.max(), 1)
            blocked = sum(np.roll(x, (-y, -z), axis=(1, 2)) for y, z in offsets)
            self.assertLessEqual((blocked*x).max(), 1)

    def test_shuffled_budget_and_decoder_without_simulator(self):
        rng = np.random.default_rng(55)
        field = rng.integers(3, size=(48, 48), dtype='u1')
        offsets = ((-6, -6), (-6, -2), (-6, 6))
        graph = b.design.frozen()
        plan = b.plan(offsets)
        x, ctrl = b.panels(plan), b.panels(plan, [77, 99])
        np.testing.assert_equal(x.sum(0), ctrl.sum(0))
        np.testing.assert_equal(x.sum((1, 2)), ctrl.sum((1, 2)))
        self.assertFalse(np.array_equal(x, ctrl))
        y = b.world.step(x, field, offsets)
        with patch.object(b.world, '_advance', side_effect=AssertionError):
            labels, uncertain = b.design.decode(graph, x, y, offsets, 1)
        self.assertEqual(uncertain, 0)
        np.testing.assert_equal(labels, field)

    def test_independent_count_and_projection_spacing(self):
        audit = bucket_audit.audit()
        self.assertEqual(audit['failures'], 0)
        self.assertEqual(audit['histogram'], {'3': 542208, '4': 234008})
        for triple in b.hard_cases(55):
            _, _, a, c = b.plan(triple)
            residues = [(a*y+c*x) % 48 for y, x in triple]
            self.assertTrue(all(12 <= (u-v) % 48 <= 36 for u, v in combinations(residues, 2)))

    def test_replay_and_budget_tampering(self):
        r = b.run(15400113, True)
        b.verify(r)
        self.assertTrue(r['decision']['passed'])
        r['budget']['plan'] -= 1
        with self.assertRaises(ValueError):
            b.verify(r)
