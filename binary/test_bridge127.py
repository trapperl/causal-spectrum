"""127. Exhaustive six-site posterior checks and calibration controls."""
from collections import defaultdict
from itertools import product
import json
from unittest import TestCase

import numpy as np

import bridge127 as bridge
import layout125 as layouts


old = layouts.old


def panel(bit, *origins):
    return bit, old.old.coloring._board(list(origins))


class Bridge(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = bridge.design.frozen()
        # Deliberately list shifts in a different order for each command.
        cls.offsets = [((0, 2), (1, 0), (0, 1)), ((0, 1), (0, 2), (1, 0))]
        cls.first = ((0, 1), (0, 2), (1, 0))
        cls.base = np.full((48, 48), 2, 'u1')
        cls.base[0, :6] = 0
        x = ((np.indices((48, 48))[0] % 4) == np.arange(4)[:, None, None]).astype('u1')
        y = old.world.step(x, cls.base, cls.first)
        cls.views = [bridge.solver.inspect(cls.graph, b, shifts, x, y)
                     for b, shifts in enumerate(cls.offsets)]
        cls.q = bridge.inspect(cls.graph, cls.views, cls.offsets, [None, None])
        cls.guess = cls.q.fixed.copy()
        for b in (0, 1):
            cls.guess[b, :6] = cls.q.dest[b, np.arange(6), ((np.arange(6)+b) % 3 == 0).astype(int)]

    def test_factorization(self):
        np.testing.assert_array_equal(self.q.sites, np.arange(6))
        self.assertEqual(self.q.info['log2_maps'], 7)
        self.assertEqual(self.q.info['shifts'], [[[0, 1], [0, 2]]]*2)
        self.assertEqual(self.q.info['orders'], [[1, 2, 0], [0, 2, 1]])
        self.assertEqual(self.q.info, json.loads(json.dumps(self.q.info)))
        self.assertTrue(all(not x.flags.writeable for x in (self.q.sites, self.q.dest, self.q.fixed)))

    def _enumerate(self, panels):
        # Use the simulator to partition all 128 worlds by complete responses.
        groups = defaultdict(list)
        for flip, assignment in product(range(2), product(range(2), repeat=6)):
            orders = [1, 2, 0] if not flip else [0, 2, 1]
            second = self.first if not flip else (self.first[1], self.first[0], self.first[2])
            law = self.first, second
            field = self.base.copy()
            field[0, :6] = assignment
            responses = tuple(old.world.step(x, field, law[b]).tobytes() for b, x in panels)
            groups[responses].append((orders, np.stack([old.design.indices(d, field) for d in law])))
        for response, members in groups.items():
            answers = [np.frombuffer(r, 'u1').reshape(48, 48) for r in response]
            routes, pending, info = bridge.decode(self.q, panels, answers, self.guess)
            orders, possible = zip(*members)
            changed = (np.stack(possible) != possible[0]).any(0)
            np.testing.assert_array_equal(pending, changed)
            self.assertEqual(info['unresolved_links'], int(changed.sum()))
            self.assertEqual(info['pending'], int(changed.any(0).sum()))
            self.assertEqual(1 << info['remaining'], len(members))
            self.assertEqual(sorted(info['orders']), sorted([list(p) for p in set(map(tuple, orders))]))
            self.assertEqual(info, json.loads(json.dumps(info)))
            self.assertTrue(any(np.array_equal(routes, m) for m in possible))
            self.assertEqual((routes != self.guess).sum(), min((m != self.guess).sum() for m in possible))
        return len(groups)

    def test_one_repeated_site(self):
        panels = [panel(0, 0, 2, 4, 5), panel(1, 1, 3, 5)]
        self.assertEqual(self._enumerate(panels), 128)

    def test_blocked_anchor_and_ambiguous_links(self):
        panels = [panel(0, 0, 1, 2, 3), panel(1, 0, 4, 5)]
        self.assertLess(self._enumerate(panels), 128)

    def test_three_board_fallback(self):
        panels = [panel(1, 0, 2, 4), panel(1, 1, 3, 5), panel(0, 0)]
        self.assertEqual(self._enumerate(panels), 128)

    def test_reject_bad_panels_and_impossible_reply(self):
        for panels in ([panel(0, 0, 1, 2), panel(1, 3, 4, 5)],
                       [panel(0, 0, 1, 2), panel(0, 2, 3, 4, 5)],
                       [panel(0, 0, 1, 2), panel(1, 2, 3, 4, 6)],
                       [panel(0, 0, 1, 2), panel(1, 1, 2, 3, 4, 5)]):
            with self.assertRaises(ValueError):
                bridge.decode(self.q, panels, [x for _, x in panels], self.guess)
        panels = [panel(0, 0, 2, 4, 5), panel(1, 1, 3, 5)]
        with self.assertRaises(ValueError):
            bridge.decode(self.q, panels, [np.zeros_like(self.base)]*2, self.guess)

    def test_reject_existing_pin_and_missing_shifts(self):
        self.assertIsNone(bridge.inspect(self.graph, self.views, self.offsets, [(0, (0, 1)), None]))
        self.assertIsNone(bridge.inspect(self.graph, self.views,
                                         [self.offsets[0][:2], self.offsets[1]], [None]*2))
        with self.assertRaisesRegex(ValueError, 'graph'):
            bridge.inspect((-1, self.graph[1]), self.views, self.offsets, [None]*2)

    def test_development_controls(self):
        for group in layouts.GROUPS:
            case = layouts.setting(15400128, group)
            c = layouts.calibrate(15400128, group, self.graph, *case)
            q = bridge.inspect(self.graph, *c[:3])
            if group == 'blind':
                self.assertEqual(q.info['min_grains'], 1435)
            else:
                self.assertIsNone(q)
