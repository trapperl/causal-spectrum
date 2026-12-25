"""Check inverse propagation against independent forward simulation."""
from itertools import product
from unittest import TestCase

import numpy as np

import spectrum_endings as inverse
import world126


class Endings(TestCase):
    def test_all_short_chains_and_partial_observations(self):
        # Enumerate all chain lengths, splits, inputs and ternary outputs
        # through six sites. An independent simulator supplies the relation.
        for size in range(2, 7):
            inputs = np.array(list(product((0, 1), repeat=size)), dtype='u1')
            board = np.zeros((len(inputs), 24, 24), dtype='u1')
            board[:, 0, :size] = inputs
            for split in range(1, size):
                links = np.zeros((1, 24, 24, 2), dtype=bool)
                links[0, 0, :split, 0] = True
                links[0, 0, size:, 0] = True
                links[0, 0, -1, 0] = False
                actual = world126.step(board, links, 0)[:, 0, :size]
                for output in product((0, 1, inverse.UNKNOWN), repeat=size):
                    y = np.asarray(output)
                    matches = inputs[((actual == y) | (y == inverse.UNKNOWN)).all(1)]
                    expected = None
                    if len(matches):
                        expected = tuple(np.where(matches.min(0) == matches.max(0),
                                                  matches[0], inverse.UNKNOWN))
                    self.assertEqual(inverse._inverse(split, output), expected)

    def test_every_six_move_word_and_suffix_survives(self):
        rng = np.random.default_rng(719)
        links = rng.integers(2, size=(24, 24, 2), dtype='u1')
        start = (rng.integers(4, size=(1, 24, 24)) == 0).astype('u1')
        rejected = 0
        for word in product((0, 1), repeat=6):
            board = start
            for b in word:
                board = world126.step(board, links[None], b)
            choices = inverse.endings(links, board[0], len(word))
            self.assertIn(word, choices)
            self.assertEqual(choices, tuple(sorted(set(choices))))
            rejected += 64-len(choices)
            self.assertIn(word[-2:], inverse.endings(links, board[0], 2))
        self.assertGreater(rejected, 0)

    def test_seams_and_long_or_unbroken_rings(self):
        links = np.zeros((24, 24, 2), bool)
        links[:, -2:, 0] = True
        links[-2:, :, 1] = True
        # One cut and 24 sites in each chain. Ignore the whole chain,
        # including the part crossing the seam. Then test no cuts.
        goal = np.eye(24, dtype=bool)
        all_words = tuple(product((0, 1), repeat=8))
        self.assertEqual(inverse.endings(links, goal, 8), all_words)
        links[:] = True
        self.assertEqual(inverse.endings(links, goal, 8), all_words)
        # Short chain crossing each seam. Check both coordinates.
        links[:] = False
        links[:, 1, 0] = links[:, -1, 0] = True
        links[1, :, 1] = links[-1, :, 1] = True
        for cmd in (0, 1):
            sites = [s for s, _, _ in inverse._chains(links, cmd)]
            self.assertIn((23, 0) if cmd == 0 else (552, 0), sites)

    def test_empty_and_full_and_contract(self):
        rng = np.random.default_rng(720)
        links = rng.integers(2, size=(24, 24, 2), dtype='u1')
        for value in (0, 1):
            goal = np.full((24, 24), value)
            self.assertEqual(inverse.endings(links, goal, 8), tuple(product((0, 1), repeat=8)))
            self.assertEqual(inverse.endings(links, goal, 0), ((),))
        for depth in (-1, 9, True, 2.0):
            with self.assertRaises(ValueError):
                inverse.endings(links, goal, depth)
        for bad_map, bad_goal in ((links[0], goal), (links, goal[0]),
                                  (links+1, goal), (links, -goal)):
            with self.assertRaises(ValueError):
                inverse.endings(bad_map, bad_goal, 1)
