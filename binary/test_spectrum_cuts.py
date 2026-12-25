"""Independent verification of the directed-cut screen on complete maps."""
from unittest import TestCase

import numpy as np

from spectrum_cuts import Cuts, _closed_sets
import spectrum_demo as demo
import world126


class ClosedSets(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.links = demo._layout(32640100, 3)
        cls.start, _ = demo._challenge(32640100, 20)

    def test_reference_graph_walk_in_both_directions(self):
        edges = [[[] for _ in range(576)] for _ in range(2)]
        for i in range(576):
            y, x = divmod(i, 24)
            for bit, (dy, dx) in enumerate(((0, 1), (1, 0))):
                sign = 1 if self.links[y, x, bit] else -1
                j = ((y+dy*sign) % 24)*24 + (x+dx*sign) % 24
                edges[0][i].append(j)
                edges[1][j].append(i)
        expected = set()
        for reverse, graph in enumerate(edges):
            for i in range(576):
                pending = [i]
                reached = {i}
                while pending:
                    for j in graph[pending.pop()]:
                        if j not in reached:
                            pending.append(j)
                            reached.add(j)
                mask = sum(1 << j for j in reached)
                expected.add(mask ^ ((1 << 576)-1 if reverse else 0))
        got = {int.from_bytes(row.tobytes(), 'little') for row in _closed_sets(self.links)}
        self.assertEqual(got, expected)

    def test_every_short_solution_survives(self):
        # Enumerate every five-command path with the independent simulator.
        levels = [self.start[None].astype('u1')]
        for _ in range(5):
            children = [world126.step(levels[-1], self.links, b) for b in (0, 1)]
            levels.append(np.stack(children, axis=1).reshape(-1, 24, 24))
        rejected = 0
        for word, goal in enumerate(levels[-1]):
            cuts = Cuts(self.links, goal)
            for depth, candidates in enumerate(levels):
                live = cuts.live(candidates)
                self.assertTrue(live[word >> (5-depth)])
                rejected += int((~live).sum())
        self.assertGreater(rejected, 0)

    def test_wrapped_sink_and_total_conservation(self):
        # Corners form a closed 2×2 square spanning both torus seams.
        links = np.zeros((24, 24, 2), bool)
        links[:, 23, 0] = True
        links[23, :, 1] = True
        goal = np.zeros((24, 24), bool)
        goal[12, 12] = True
        boards = np.zeros((132, 24, 24), bool)
        boards[0] = goal
        boards[1, 0, 0] = True
        boards[2, 23, 23] = True
        boards[3] = True
        boards[-1] = goal
        cuts = Cuts(links, goal)
        expected = np.zeros(len(boards), bool)
        expected[[0, -1]] = True
        for dtype in (bool, 'u1'):
            got = cuts.live(boards.astype(dtype))
            self.assertEqual(got.dtype, np.bool_)
            np.testing.assert_array_equal(got, expected)
        self.assertEqual(cuts.live(boards[:0]).shape, (0,))

    def test_no_informative_cut(self):
        # All moves point right/down. Every vertex can reach every other.
        links = np.ones_like(self.links)
        cuts = Cuts(links, self.start)
        self.assertEqual(len(cuts.masks), 0)
        np.testing.assert_array_equal(cuts.live(np.stack((self.start, ~self.start))),
                                      [True, False])

    def test_malformed_input(self):
        with self.assertRaises(ValueError):
            Cuts(self.links[..., 0], self.start)
        with self.assertRaises(ValueError):
            Cuts(self.links, self.start.astype('u1')*2)
        cuts = Cuts(self.links, self.start)
        for bad in (self.start, self.start[None, :23], self.start[None].astype('u1')*2):
            with self.assertRaises(ValueError):
                cuts.live(bad)
