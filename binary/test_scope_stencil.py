import unittest
from unittest.mock import patch

import numpy as np

import scope_stencil as s


class Stencil(unittest.TestCase):
    def test_intersect_departures_at_same_origin(self):
        x = np.zeros((3, s.N, s.N), 'u1')
        y = np.zeros_like(x)
        x[:2, 0, 0] = 1
        y[:2, -6, 6] = 1
        # A different grain creates a distractor on each of two boards.
        x[0, 2, 4] = x[1, 5, 2] = 1
        y[0, 2, 3] = y[1, 5, 1] = 1
        with patch.object(s.world, 'step', side_effect=AssertionError):
            result = s.discover(x, y, (1, 2, 3))
        # Both distractors see only their own arrival inside the search window.
        self.assertEqual(result[1], {(0, -1): 1})
        self.assertEqual(result[2], {(-6, 6): 1, (0, -1): 2})
        self.assertEqual(result[3], result[2])

    def test_variable_count_and_no_departures(self):
        x = np.zeros((4, s.N, s.N), 'u1')
        y = np.zeros_like(x)
        deltas = [(-4, 1), (5, -2), (0, 3), (3, 4)]
        for i, (dy, dx) in enumerate(deltas):
            x[i, i, 0] = y[i, i+dy, dx] = 1
        found = s.discover(x, y, (1, 2, 4))
        for n in (1, 2, 4):
            self.assertEqual(found[n], dict.fromkeys(deltas[:n], 1))
        self.assertEqual(s.discover(x, x, (4,)), {4: {}})

    def test_probes_on_irregular_fields(self):
        graph = s.design.frozen()
        rng = np.random.default_rng(112)
        layout = rng.integers(3, size=(s.N, s.N), dtype='u1')
        for seed in range(10):
            for bit, offsets in enumerate(s.world.draw(seed)):
                shuffled_order = offsets[::-1]
                x = s.design.boards(s.design.design(shuffled_order))
                hits = sum(np.roll(x, d, axis=(1, 2)) for d in offsets)
                self.assertEqual(hits.max(), 1)
                y = s.world.step(x, layout, offsets)
                labels, count = s.design.decode(graph, x, y, shuffled_order, bit)
                self.assertEqual(count, 0)
                np.testing.assert_equal(2-labels, layout)

    def test_frozen_forecast_with_independent_commands(self):
        stencils = s.world.draw(51)
        layout = s.patches._field(333)
        start = s.patches._scenes(333, 14, 1)[0]
        routes = [s.design.indices(v, layout) for v in stencils]
        cmds = np.array([1, 1, 0, 1], 'u1')
        with patch.object(s.world, 'step', side_effect=AssertionError), \
                patch.object(s.world, '_advance', side_effect=AssertionError):
            path = s.forecast(s.design.frozen(), routes, start, cmds)
        self.assertFalse(path.flags.writeable)
        for j in range(2):
            x = start
            for t, bit in enumerate(cmds):
                x = s.world.step(x, layout, stencils[j ^ bit])
                np.testing.assert_equal(path[t+1, j], x)

    def test_missing_evidence_cannot_use_diagnostic(self):
        with patch.object(s, 'discover', return_value={n: {} for n in s.PREFIXES}):
            w = s._trial(15400112, s.design.frozen())
        self.assertGreater(w['mistakes'][0], 0)
        self.assertEqual(w['mistakes'][-2:], [0, 0])
        self.assertTrue(all(not any(a['recovered']) for a in w['actions']))

    def test_replay_rejects_changed_evidence(self):
        r = s.run(15400112, True)
        s.verify(r)
        r['worlds'][0]['actions'][0]['witnesses']['8'] = []
        r['digest'] = s.shared_run.digest(r['worlds'])
        with self.assertRaises(ValueError):
            s.verify(r)
