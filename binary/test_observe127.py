"""Integration checks on separate development worlds, with a counted observer."""
from unittest import TestCase

import numpy as np

import layout125
import observe127
import scope_anchor


old = layout125.old


class Dispatch(TestCase):
    def check_family(self, seed, case, mode, count, use127=False):
        if use127:
            source, pair, field = scope_anchor.setting(seed, case)
            truth = pair[1]
            case = 'blind'
        else:
            source, truth, field = layout125.setting(seed, case)
        graph = old.design.frozen()
        c = layout125.calibrate(seed, case, graph, source, truth, field)
        def fail(*args):
            self.fail('Unexpected observation')
        maps, _, pending, _, _ = old._models(graph, c, fail)
        inquiry = observe127.prepare(graph, *c[:3])
        self.assertEqual((inquiry.method, len(inquiry.panels)), (mode, count))
        expected = [(b, x.tobytes()) for b, x in inquiry.panels]
        used = []
        def observe(b, x):
            self.assertFalse(x.flags.writeable)
            used.append((b, x.tobytes()))
            return old.world.step(x, field, truth[b])
        routes, opened, _ = inquiry.resolve(maps['safe'], pending['safe'], observe)
        self.assertEqual(used, expected)
        self.assertEqual(opened.shape, (2, 2304))
        if mode == 'unchanged':
            np.testing.assert_array_equal(routes, maps['safe'])
            np.testing.assert_array_equal(opened, np.broadcast_to(pending['safe'], routes.shape))
        if case != 'mixed':
            actual = np.stack([old.design.indices(t, field) for t in truth])
            np.testing.assert_array_equal(routes, actual)
            self.assertFalse(opened.any())
        else:
            self.assertTrue(opened.any())

    def test_old_cases(self):
        for name in ('unique', 'mixed'):
            self.check_family(15400128, name, 'unchanged', 0)
        for name in ('paired', 'changed'):
            self.check_family(15400128, name, 'witness125', 2)

    def test_new_cases(self):
        self.check_family(15400128, 'blind', 'anchor127', 2)
        self.check_family(15400131, 'saturated', 'anchor127', 3, use127=True)
        self.check_family(15400132, 'obstructed', 'anchor127', 3, use127=True)
