"""Packed moves, anytime guarantees and independent replay on the public fixture."""
from itertools import product
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import spectrum_demo as demo
import spectrum_plan
import spectrum_refine as refine
import world126


class Refine(TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/'results/spectrum/demo.json'
        cls.record = json.loads(path.read_bytes())['receiver']['goals']
        cls.links = demo._layout(demo.SEED, 3)
        cls.start, word = demo._challenge(demo.SEED, 20)
        cls.targets = demo._replay(cls.links, cls.start, word)

    def test_packed_both_axes(self):
        rng = np.random.default_rng(314159)
        boards = rng.integers(2, size=(17, 24, 24)).astype(bool)
        links = rng.integers(2, size=(*boards.shape, 2)).astype(bool)
        # Empty and full, isolated seam crossings, then two incoming grains
        # colliding at (0, 0) across either seam.
        boards[:6] = False
        boards[1] = True
        boards[2:4, 0, 23] = True
        boards[3, 0, 1] = True
        boards[4:6, 23, 0] = True
        boards[5, 1, 0] = True
        links[:6] = False
        links[2:4, 0, 23, 0] = True
        links[4:6, 23, 0, 1] = True
        packed = refine._pack(boards)
        self.assertEqual(packed.shape, (17, 24))
        self.assertEqual(packed.dtype, np.uint32)
        self.assertEqual(packed[2, 0], 1 << 23)
        for bit in (0, 1):
            expected = world126.step(boards.astype('u1'), links, bit)
            plus = refine._pack(links[..., bit])
            moved = refine._step(packed, plus, bit)
            self.assertEqual(moved.dtype, np.uint32)
            self.assertTrue((moved < 1 << 24).all())
            unpacked = (moved[..., None] >> np.arange(24)) & 1
            np.testing.assert_array_equal(unpacked, expected)

        # Both axes in a single call, broadcasting one map over many starts.
        plus = refine._pack(np.moveaxis(self.links, -1, 0))[:, None]
        moved = refine._step(packed, plus, np.arange(2)[:, None, None])
        expected = np.stack([world126.step(boards.astype('u1'), self.links, bit)
                             for bit in (0, 1)])
        np.testing.assert_array_equal(moved, refine._pack(expected))

    def _checked(self, goal, steps, **opts):
        with patch.object(world126, 'step', side_effect=AssertionError('Simulator in search')):
            results = list(refine.search(self.links, self.start, goal, steps, **opts))
        for result in results:
            self.assertIsInstance(result, spectrum_plan.Plan)
            self.assertEqual(len(result.commands), steps)
            self.assertTrue(all(bit in (0, 1) for bit in result.commands))
            actual = demo._replay(self.links, self.start, result.commands)[-1]
            np.testing.assert_array_equal(result.end, actual)
            self.assertEqual(result.distance, int((actual != goal).sum()))
            self.assertEqual(result.exact, result.distance == 0)
        for left, right in zip(results, results[1:]):
            self.assertLessEqual(right.distance, left.distance)
            self.assertGreater(right.expanded, left.expanded)
            self.assertFalse(left.exact)
        return results

    def test_preserve_saved_successes(self):
        for steps in (8, 16, 24):
            result, = self._checked(self.targets[steps-1], steps, retries=64)
            saved = self.record[str(steps)]['combined']
            self.assertTrue(result.exact)
            self.assertEqual(result.commands, tuple(map(int, saved['commands'])))
            self.assertEqual(result.expanded, saved['expanded'])

    def test_development_goal(self):
        plans = self._checked(self.targets[-1], 32)
        self.assertEqual(len(plans), 2)
        saved = self.record['32']['combined']
        self.assertEqual(plans[0].commands, tuple(map(int, saved['commands'])))
        self.assertEqual(plans[0].distance, saved['actual_distance'])
        self.assertEqual(plans[0].expanded, saved['expanded'])
        self.assertTrue(plans[-1].exact)

    def test_unreachable_budget_never_loses_incumbent(self):
        goal = self.targets[7].copy()
        goal[0, 0] ^= True  # Every command conserves grain count.
        baseline, = self._checked(goal, 8, width=4, retries=0)
        plans = self._checked(goal, 8, width=4, retries=3)
        self.assertEqual(len(plans), 4)
        self.assertEqual(plans[0].commands, baseline.commands)
        self.assertEqual(plans[0].expanded, baseline.expanded)
        self.assertFalse(plans[-1].exact)

    def test_exhaust_short_pairs_and_count_work(self):
        # At seven steps each end is one bit. Four pairs span all 128 words.
        goal = self.targets[6].copy()
        goal[1, 1] ^= True
        best = min(int((demo._replay(self.links, self.start, w)[-1] != goal).sum())
                   for w in product((0, 1), repeat=7))
        moves = 0

        def count(fn, dims):
            def wrapper(*args):
                nonlocal moves
                out = fn(*args)
                moves += int(np.prod(out.shape[:-dims]))
                return out
            return wrapper

        with patch.object(world126, 'predict', count(world126.predict, 2)), \
                patch.object(refine, '_step', count(refine._step, 1)):
            plans = self._checked(goal, 7, width=1, retries=64)
        self.assertEqual(len(plans), 5)
        self.assertEqual(plans[-1].distance, best)
        self.assertEqual(plans[-1].expanded, moves)

    def test_contract(self):
        for steps, retries in [(3, 0), (33, 0), (8, -1), (8, 65), (8, True), (8, 1.0)]:
            with self.assertRaises(ValueError):
                list(refine.search(self.links, self.start, self.start, steps, retries=retries))
