from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

import scope_design as d


class Design(unittest.TestCase):
    def test_minimum_colorings_and_wrap(self):
        for require_open, plan in [(False, (3, 0, 1)), (True, (4, 2, 1))]:
            self.assertEqual(d.design(d.OFFSETS, require_open), plan)
            x = d.boards(plan)
            self.assertTrue((x.sum(0) == 1).all())
            self.assertTrue((x.sum((1, 2)) == d.N*d.N//plan[0]).all())
            potential = sum(np.roll(x, delta, axis=(1, 2)) for delta in d.OFFSETS)
            self.assertEqual(potential.max(), 1)
            self.assertEqual((potential*x).sum(), 0 if require_open else d.N*d.N)
            shuffled = d.boards(plan, [3, 1])
            np.testing.assert_equal(x.sum((1, 2)), shuffled.sum((1, 2)))
            self.assertTrue((shuffled.sum(0) == 1).all())

    def test_frozen_graph_on_local_inputs(self):
        root, nodes = d.frozen()
        self.assertFalse(nodes.flags.writeable)
        cases = 0
        for bit, state, incoming, dest, count in product(range(2), *[range(3)]*4):
            if state == 1 and count == 0:
                continue  # The grain itself contributes a proposal.
            query = {d.grid.CMD: bit, d.grid.MIDDLE: state, 0: incoming, 1: dest, 2: count}
            ref = root
            while ref >= 3:
                address, *children = nodes[ref-3]
                ref = children[query[address]]
            expected = (int(incoming == 1), int(dest != 0 or count != 1), 2)[state]
            self.assertEqual(ref, expected)
            cases += 1
        self.assertEqual(cases, 144)

    def test_decode_arbitrary_fields_without_simulator_or_true_order(self):
        graph = d.frozen()
        rng = np.random.default_rng(37)
        field = rng.integers(3, size=(48, 48), dtype='u1')
        offsets = (d.OFFSETS[2], d.OFFSETS[0], d.OFFSETS[1])
        x = d.boards(d.design(offsets))
        for bit in (0, 1):
            y = d.patches._true(x, field, bit)[0]
            with patch.object(d.patches, '_true', side_effect=AssertionError):
                labels, unresolved = d.decode(graph, x, y, offsets, bit)
            self.assertEqual(unresolved, 0)
            np.testing.assert_equal(np.array([2, 0, 1])[labels], field if bit else 2-field)

    def test_no_departures_and_contradictory_observations(self):
        graph = d.frozen()
        x = d.boards(d.design(d.OFFSETS))
        labels, count = d.decode(graph, x, x, d.OFFSETS, 0)
        self.assertTrue((labels == 1).all())
        self.assertEqual(count, 0)
        self.assertTrue((d.patches._infer(x, x) == 0).all())
        y = x.copy()
        y[0, -1, 0] = 0
        self.assertEqual(d.decode(graph, x, y, d.OFFSETS, 0)[1], 1)
        with self.assertRaises(ValueError):
            d.decode(graph, x[:2], x[:2], d.OFFSETS, 0)

    def test_transfer_order_and_replay(self):
        marks = []
        forecast, score = d.patches._forecast, d.patches._score
        def lock(*args):
            marks.append('predict')
            return forecast(*args)
        def reveal(*args):
            marks.append('score')
            return score(*args)
        with patch.object(d.patches, '_forecast', side_effect=lock), \
                patch.object(d.patches, '_score', side_effect=reveal), \
                patch.object(d.patches, '_fit', side_effect=AssertionError):
            r = d.run(15400111, True)
        self.assertEqual(marks, (['predict']*5+['score'])*2)
        self.assertTrue(r['decision']['passed'])
        d.verify(r)
        r['worlds'][0]['forecast'] = '0'*64
        r['digest'] = d.shared_run.digest(r['worlds'])
        with self.assertRaises(ValueError):
            d.verify(r)
