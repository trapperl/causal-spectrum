"""125. Exhaustive small ambiguity, controls, and the original 124 regression."""
from collections import defaultdict
from itertools import product
import json
from unittest import TestCase

import numpy as np

import probe125 as probe
import scope_counter as old


class Probe(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = probe.design.frozen()
        cls.offsets = [((0, 1), (0, 2), (1, 0)), ((0, 2), (1, 0), (0, 1))]
        color = np.indices((48, 48))[0] % 4
        x = (color == np.arange(4)[:, None, None]).astype('u1')
        cls.base = np.full((48, 48), 2, 'u1')
        cls.base[0, :7] = 0
        cls.views = []
        for bit, shifts in enumerate(cls.offsets):
            law = shifts if not bit else (shifts[2], shifts[0], shifts[1])
            y = old.world.step(x, cls.base, law)
            cls.views.append(probe.solver.inspect(cls.graph, bit, shifts, x, y))
        cls.pins = [(0, (0, 1)), None]
        cls.q = probe.prepare(cls.graph, cls.views, cls.offsets, cls.pins)
        cls.guess = np.full((2, 48*48), -1, dtype=np.int32)

    def _enumerate(self, panels):
        """Group all 128 completions by the exact responses of the simulator."""
        groups = defaultdict(list)
        for order in ((0, 2, 1), (2, 0, 1)):
            laws = self.offsets[0], tuple(self.offsets[1][i] for i in order)
            for choices in product((0, 1), repeat=6):
                field = self.base.copy()
                field[0, 1:7] = choices
                observed = tuple(old.world.step(x, field, laws[b]).tobytes() for b, x in panels)
                groups[observed].append(np.stack([old.design.indices(d, field) for d in laws]))
        for observed, routes in groups.items():
            answers = [np.frombuffer(y, 'u1').reshape(48, 48) for y in observed]
            m, links, info = probe.decode(self.q, panels, answers, self.guess, link_mask=True)
            open_links = (np.stack(routes) != routes[0]).any(0)
            np.testing.assert_array_equal(links, open_links)
            self.assertTrue(any(np.array_equal(m, route) for route in routes))
            self.assertEqual((m != self.guess).sum(), min((r != self.guess).sum() for r in routes))
            self.assertEqual(1 << info['remaining'], len(routes))
            self.assertEqual(info['pending'], open_links.any(0).sum())
            self.assertEqual(info['unresolved_links'], open_links.sum())
            self.assertEqual(info, json.loads(json.dumps(info)))
        return len(groups)

    def test_witness_on_second_command_and_both_alignments(self):
        q = self.q
        self.assertEqual((q.info['bit'], q.info['anchor']), (1, 0))
        self.assertEqual(q.info, json.loads(json.dumps(q.info)))
        self.assertEqual(q.info['certificate']['log2_maps'], 7)
        self.assertEqual(self._enumerate(q.panels), 128)
        self.assertTrue(all(not x.flags.writeable for _, x in q.panels))

    def test_matched_schedules_even_when_the_witness_is_blocked(self):
        panels = [(1, probe.coloring._board([0, 1, 2, 3])), (1, probe.coloring._board([4, 5, 6]))]
        self.assertLess(self._enumerate(panels), 128)
        random = self.q.shuffle(np.random.default_rng(9))
        self.assertEqual([int(x.sum()) for _, x in random], [4, 3])
        self._enumerate(random)

    def test_unique_no_witness_and_missing_shifts(self):
        for pins, offsets, status in (
                ([self.pins[0]]*2, self.offsets, 'unique'),
                ([None, None], self.offsets, 'unsupported'),
                (self.pins, [self.offsets[0][:2], self.offsets[1]], 'unsupported')):
            q = probe.prepare(self.graph, self.views, offsets, pins)
            self.assertEqual(q.info['status'], status)
            self.assertEqual(q.panels, ())
        blind = probe.prepare(self.graph, self.views, self.offsets, [None, None])
        self.assertEqual(blind.info['count'], 2)
        self.assertIn('witness', blind.info['reason'])

    def test_reject_altered_predictor_and_impossible_response(self):
        with self.assertRaisesRegex(ValueError, 'graph'):
            probe.prepare((-1, self.graph[1]), self.views, self.offsets, self.pins)
        with self.assertRaises(ValueError):
            probe.decode(self.q, self.q.panels, [np.zeros_like(self.base)]*2, self.guess)

    def test_original_calibration(self):
        seed = 22400028
        source, truth, field = old._setting(seed, 'double')
        c = old._calibrate(seed, 'double', self.graph, source, truth, field)
        q = probe.prepare(self.graph, *c[:3])
        self.assertEqual(q.info['certificate']['min_grains'], 1441)
        self.assertEqual(sum(x.sum() for _, x in q.panels), 1441)
        self.assertEqual(q.info['certificate']['min_boards'], len(q.panels))
        self.assertEqual(q.info['anchor'], 1056)
        answers = [old.world.step(x, field, truth[b]) for b, x in q.panels]
        m, pending, info = probe.decode(q, q.panels, answers, self.guess)
        np.testing.assert_array_equal(m, np.stack([old.design.indices(t, field) for t in truth]))
        self.assertEqual(pending.shape, (2304,))
        self.assertFalse(pending.any())
        self.assertEqual(info['remaining'], 0)
