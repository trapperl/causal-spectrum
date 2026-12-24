"""125. Check the generated calibration classes without opening score seeds."""
from unittest import TestCase

import numpy as np

import layout125 as layouts


old = layouts.old
solver = layouts.solver


class Layouts(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 15400125
        cls.graph = old.design.frozen()
        cls.laws = {k: layouts.setting(cls.seed, k) for k in layouts.GROUPS}
        cls.calibration = {k: layouts.calibrate(cls.seed, k, cls.graph, *args)
                           for k, args in cls.laws.items()}

    def test_offset_measurements_and_costs(self):
        for k, (views, offsets, pins, actions, source, _) in self.calibration.items():
            src, truth, field = self.laws[k]
            for bit, (v, action, (x, y)) in enumerate(zip(views, actions, source, strict=True)):
                self.assertEqual(set(offsets[bit]), set(src[bit]))
                self.assertEqual(set(offsets[bit]), set(truth[bit]))
                self.assertEqual(action['source'], layouts.grid._hash(x, y))
                np.testing.assert_array_equal(v.y, old.world.step(v.x, field, truth[bit]))
                isolated = int(action['source_site'] is not None)+int(pins[bit] is not None)
                self.assertEqual(action['boards'], len(x)+len(v.x)+isolated)
                self.assertEqual(action['grains'], int((x == 1).sum()+v.x.sum())+isolated)
                if pins[bit]:
                    site, answer = pins[bit]
                    self.assertEqual(answer, truth[bit][field.flat[site]])

    def test_opposite_alignments_can_give_identical_observations(self):
        src, truth, field = self.laws['changed']
        self.assertEqual(self.laws['paired'][:2], (src, src))
        self.assertEqual(truth, (src[0], src[1][::-1]))
        a = self.calibration['paired']
        # Swap materials exactly in the rows exposed by command 1. Command 0
        # cannot see these changes. This alternate field is for this test only.
        panels = a[0][1].x
        visible = ((panels == 1) & (np.roll(panels, tuple(-d for d in src[1][2]),
                                                    axis=(1, 2)) == 0)).any(0)
        twin = field.copy()
        twin[visible] = 2-field[visible]
        self.assertTrue((field != twin).any())
        b = layouts.calibrate(self.seed, 'changed', self.graph, src, truth, twin)
        self.assertEqual(a[1:4], b[1:4])
        masks, count = solver.solve(*a[:3])
        self.assertEqual(count, 2)
        self.assertTrue(((masks[0].sum(0) == 2) & (masks[1].sum(0) == 2)).any())
        self.assertTrue((old.design.indices(src[0], field) != old.design.indices(truth[0], twin)).any())

    def test_solved_control_needs_no_followup(self):
        c = self.calibration['unique']
        _, law, target = self.laws['unique']
        def fail(*args):
            self.fail('Unnecessary intervention')
        maps, costs, pending, _, _ = old._models(self.graph, c, fail)
        self.assertEqual(solver.solve(*c[:3])[1], 1)
        self.assertFalse(costs['safe'] or pending['safe'].any())
        actual = np.stack([old.design.indices(d, target) for d in law])
        np.testing.assert_array_equal(maps['safe'], actual)

    def test_no_witness_and_nonuniform_pairs(self):
        a, n = solver.solve(*self.calibration['blind'][:3])
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(a[0].sum(0), a[1].sum(0))
        self.assertTrue((a[0].sum(0) == 2).any())
        self.assertEqual(self.calibration['blind'][2], [None, None])

        b, n = solver.solve(*self.calibration['mixed'][:3])
        self.assertEqual(n, 2)
        free = (b[0].sum(0) > 1) & (b[1].sum(0) > 1)
        self.assertEqual(len(np.unique(b[0][:, free].T, axis=0)), 2)
        self.assertTrue((b[1][:, free].sum(0) == 3).any())
