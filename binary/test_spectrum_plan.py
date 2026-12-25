"""Planner regression fixtures. The scorer supplies goals and verifies replay."""
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import spectrum_plan as planner
import world126


def replay(start, links, commands):
    board = start[None].astype('u1')
    for bit in commands:
        board = world126.step(board, links, bit)
    return board[0].astype(bool)


class IntegerPlan(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(416004)
        cls.links = rng.integers(2, size=(24, 24, 2)).astype(bool)
        cls.start = rng.integers(4, size=(24, 24)) == 0
        cls.goal = replay(cls.start, cls.links, rng.integers(2, size=32))

    def test_projection_first_step_and_conservation(self):
        boards = np.stack((self.start, self.goal, ~self.goal, ~self.start,
                           np.zeros_like(self.start), np.ones_like(self.start)))
        flow = planner._Flow(self.links)
        expected = sum(world126.step(boards.astype('u1'), self.links, b)
                       for b in (0, 1)).astype(np.int64)*(planner.Q//2)
        np.testing.assert_array_equal(flow.project(boards, 1), expected.reshape(len(boards), -1))
        projected = flow.project(boards, 64)
        self.assertEqual(projected.dtype, np.int64)
        self.assertTrue(((0 <= projected) & (projected <= planner.Q)).all())
        np.testing.assert_array_equal(projected.sum(1), boards.sum((1, 2))*planner.Q)

    def test_integer_log_cost(self):
        self.assertEqual(planner._COST[0], planner._COST[1])
        self.assertTrue((np.diff(planner._COST) <= 0).all())
        for i in range(planner.BITS+1):
            self.assertEqual(planner._COST[1 << i], 64*(planner.BITS-i))

    def test_graph_only_search_and_independent_replay(self):
        with patch.object(world126, 'step', side_effect=AssertionError('Simulator used')):
            result = planner.plan(self.links, self.start, self.goal, 32)
        self.assertEqual(len(result.commands), 32)
        self.assertTrue(result.exact)
        self.assertEqual(result.distance, 0)
        self.assertLessEqual(result.expanded, 2*16*32)
        np.testing.assert_array_equal(result.end, self.goal)
        np.testing.assert_array_equal(replay(self.start, self.links, result.commands), result.end)

    def test_best_short_endpoint_by_enumeration(self):
        # A different number of grains deliberately makes this goal unreachable.
        goal = self.goal.copy()
        goal[0, 0] ^= True
        result = planner.plan(self.links, self.start, goal, 5)
        best = min((int((replay(self.start, self.links, bits) != goal).sum()), bits)
                   for bits in product(range(2), repeat=5))
        self.assertFalse(result.exact)
        self.assertEqual((result.distance, result.commands), best)
        np.testing.assert_array_equal(replay(self.start, self.links, result.commands), result.end)

    def test_duplicate_boards_and_empty_word(self):
        full = np.ones_like(self.start)
        same = planner.plan(self.links, full, full, 64, width=1)
        self.assertEqual(same.commands, (0,)*64)
        self.assertEqual(same.expanded, 128)
        empty = planner.plan(self.links, full, full, 0)
        self.assertEqual((empty.commands, empty.distance, empty.expanded), ((), 0, 0))
        self.assertFalse(np.shares_memory(empty.end, full))

    def test_input_contract(self):
        for steps, width in [(-1, 2), (65, 2), (1, 0), (1, 257), (True, 1), (1, 2.5)]:
            with self.assertRaises(ValueError):
                planner.plan(self.links, self.start, self.goal, steps, width)
        for links in (self.links[..., 0], self.links.astype('i1')):
            with self.assertRaises(ValueError):
                planner.plan(links, self.start, self.goal, 1)
