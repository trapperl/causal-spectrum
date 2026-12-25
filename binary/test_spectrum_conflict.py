"""Verify repair sets against maps that actually reach each target."""
from itertools import product
from unittest import TestCase

import numpy as np

import spectrum_choice_worlds as worlds
import spectrum_conflict as conflict
import spectrum_demo as demo
import spectrum_endings
import world126


class Conflicts(TestCase):
    def test_every_sign_and_every_three_move_word(self):
        # Start near the two seams. Use the simulator to construct a reachable
        # target under every possible one-sign change, without a planner.
        links = demo._layout(32640100, 3)
        start = np.zeros((24, 24), dtype='u1')
        start[0, 0] = start[0, 1] = start[22, 0] = 1
        maps = np.broadcast_to(links, (links.size,)+links.shape).copy()
        ids = np.arange(links.size)
        maps.reshape(links.size, -1)[ids, ids] ^= True
        reached = {}
        for word in product((0, 1), repeat=3):
            states = np.broadcast_to(start, (links.size,)+start.shape)
            for b in word:
                states = world126.step(states, maps, b)
            for i, board in enumerate(states):
                reached.setdefault(board.tobytes(), set()).add(i)
        rejected = 0
        for key, corrections in reached.items():
            goal = np.frombuffer(key, dtype='u1').reshape(start.shape)
            suspects = conflict.suspects(links, start, goal, 3)
            if suspects is not None:
                rejected += 1
                self.assertTrue(suspects.ravel()[list(corrections)].all())
        self.assertGreater(rejected, 0)

    def test_hidden_exception_in_development_world(self):
        book, actual, start, goal, _ = worlds.setup(32640100, 'exception')
        model = book.world('target').resolve(allow_transfer=True)
        self.assertFalse(spectrum_endings.endings(model.links, goal, 6))
        suspects = conflict.suspects(model.links, start, goal, 32)
        self.assertIsNotNone(suspects)
        unmeasured = suspects & ~model.measured
        self.assertTrue(unmeasured[model.links != actual].all())
        self.assertLessEqual(int(unmeasured.sum()), 6)
        self.assertIsNone(conflict.suspects(actual, start, goal, 32))

    def test_closed_set_at_seam_must_gain_an_exit(self):
        # Every edge between the four corners remains within the four corners.
        links = np.zeros((24, 24, 2), dtype=bool)
        links[:, -1, 0] = True
        links[-1, :, 1] = True
        start = np.zeros((24, 24), dtype=bool)
        start[0, 0] = True
        goal = np.zeros_like(start)
        goal[0, 1] = True
        possible = conflict.suspects(links, start, goal, 1)
        self.assertTrue(possible[0, 0, 0])
        self.assertFalse(possible[1:-1].any())
        self.assertFalse(possible[:, 1:-1].any())
        self.assertFalse(conflict.suspects(links, start, ~goal, 1).any())

    def test_contract(self):
        links = np.ones((24, 24, 2), dtype='u1')
        x = np.eye(24, dtype='u1')
        for steps in (0, 33, 0.5, True):
            with self.assertRaises(ValueError):
                conflict.suspects(links, x, x, steps)
        for a, b, c in ((links[0], x, x), (links, x[0], x), (links, x, x+1)):
            with self.assertRaises(ValueError):
                conflict.suspects(a, b, c, 3)
