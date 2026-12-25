"""Forward execution and integer math checks for the two-budget planner."""
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import spectrum_check as check
import spectrum_demo as demo
import spectrum_guided as g
import spectrum_plan as base
import world126


class Guided(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.links, cls.model, _ = check._layout(demo.SEED, True)
        cls.start, word = demo._challenge(demo.SEED, 20)
        cls.path = demo._replay(cls.links, cls.start, word)

    def test_balanced_design_and_short_exhaustion(self):
        choices = list(product((0, 1), repeat=6))
        packed, complete = g._words(26, choices)
        self.assertFalse(complete)
        words = np.unpackbits(packed.view('u1'), bitorder='little').reshape(26, 64)
        for i in range(20):
            self.assertEqual(int(words[i].sum()), 32)
            for j in range(i):
                np.testing.assert_array_equal(np.bincount(2*words[i]+words[j]), [16]*4)
        self.assertEqual(len(set(map(tuple, words[20:].T))), 4)
        packed, complete = g._words(9, choices[:5])
        self.assertTrue(complete)
        words = np.unpackbits(packed.view('u1'), bitorder='little').reshape(9, 64)
        self.assertEqual(set(map(tuple, words.T)),
                         {p+s for p in product((0, 1), repeat=3) for s in choices[:5]})

    def test_all_lanes_with_mixed_and_common_commands(self):
        boards = np.stack([self.start, self.path[2], np.eye(24, dtype=bool), ~self.start])
        packed, _ = g._words(13, [(0, 1, 1, 0, 0, 0)])
        result = g._Futures(self.links).run(boards, packed)
        words = np.unpackbits(packed.view('u1'), bitorder='little').reshape(13, 64)
        actual = np.broadcast_to(boards[:, None], (4, 64, 24, 24)).astype('u1')
        for row in words:
            a, b = (world126.step(actual.reshape(-1, 24, 24), self.links, cmd).reshape(actual.shape)
                    for cmd in (0, 1))
            actual = np.where(row[None, :, None, None], b, a)
        unpacked = np.unpackbits(result.copy().view('u1'), axis=1, bitorder='little')
        np.testing.assert_array_equal(unpacked.T.reshape(actual.shape), actual)
        error = (actual != self.path[9]).sum((2, 3))
        i, lane = map(int, np.unravel_index(error.argmin(), error.shape))
        self.assertEqual(g._closest(result, self.path[9]), (i, lane, int(error.min())))
        self.assertEqual(g._score(result, self.path[9]).dtype, np.int64)

    def test_zero_and_maximum_count_residual(self):
        blank = np.zeros((24, 24), bool)
        states = np.zeros((576, 2), np.uint64)
        states[:, 1] = g.FULL
        low, high = g._score(states, blank)
        self.assertEqual(low, 576*g.LOSS[64])
        self.assertEqual(high, 576*g.LOSS[0]+(576*(32*2**30+2**36) >> 29))

    def test_public_recovery_and_independent_replay(self):
        original = self.start.copy()
        goal = self.path[-1].copy()
        stream = self.model.guided(original, goal, 32)
        first = next(stream)
        self.assertEqual(first.distance, 108)
        original[:] = goal[:] = False
        with patch.object(world126, 'step', side_effect=AssertionError('Simulator in search')):
            result, = stream
        self.assertTrue(result.exact)
        self.assertGreater(result.expanded, first.expanded)
        self.assertFalse(result.end.flags.writeable)
        actual = demo._replay(self.links, self.start, result.commands)
        np.testing.assert_array_equal(result.end, self.path[-1])
        np.testing.assert_array_equal(actual, self.model.forecast(self.start, result.commands))

    def test_short_goals_need_no_retry(self):
        for steps in (8, 16, 24):
            original = self.model.plan(self.start, self.path[steps-1], steps)
            answer, = self.model.guided(self.start, self.path[steps-1], steps)
            self.assertTrue(answer.exact)
            self.assertEqual(answer.commands, original.commands)
            self.assertEqual(answer.expanded, original.expanded)

    def test_no_false_success_and_work_caps(self):
        goal = self.path[-1].copy()
        goal[12, 0] ^= True
        first = self.model.plan(self.start, goal, 32)
        result, stats = g.retry(self.model.links, self.start, goal, first)
        self.assertFalse(result.exact)
        self.assertEqual(first.commands, result.commands)
        self.assertEqual(stats['packed'], 0)
        self.assertTrue(stats['cuts'] or not stats['endings'])
        # A short miss with a deliberately weak first answer can be recovered
        # directly by exhausting the surviving words in one packed update.
        goal = self.path[5]
        fake = base.Plan((0,)*6, self.start, False, 0, int((self.start != goal).sum()))
        best, stats = g.retry(self.model.links, self.start, goal, fake)
        self.assertTrue(best.exact)
        self.assertEqual(stats['projected'], 0)
        self.assertEqual(stats['packed'], 6)
        self.assertEqual(best.expanded, 6*64+6)

    def test_input_contract(self):
        for steps in [True, 0, 33, -1, 32.0]:
            with self.assertRaises(ValueError):
                next(self.model.guided(self.start, self.path[-1], steps))

    def test_repair_checks_edits_within_remaining_budget(self):
        prefix = (1, 0, 1, 0, 0, 1, 0, 0)
        changed = (0,)+prefix[1:]
        goal = demo._replay(self.links, self.start, changed)[-1]
        distance = int((demo._replay(self.links, self.start, prefix)[-1] != goal).sum())
        self.assertGreater(distance, 0)
        args = (g._Futures(self.links), self.start, goal,
                [prefix[-6:]], prefix, distance)
        self.assertEqual(g._repair(*args, 7), (prefix, distance, 0))
        word, best, work = g._repair(*args, 8)
        self.assertEqual((best, work), (0, 8))
        np.testing.assert_array_equal(demo._replay(self.links, self.start, word)[-1], goal)

    def test_separate_action_per_lane_and_batch(self):
        rng = np.random.default_rng(921)
        boards = np.stack([self.start, self.path[-1]])
        masks = rng.bit_generator.random_raw((5, 2))
        values = g._Futures(self.links).run(boards, masks)
        for i in range(2):
            single = g._Futures(self.links).run(boards[i:i+1], masks[:, i])
            np.testing.assert_array_equal(values[:, i], single[:, 0])
