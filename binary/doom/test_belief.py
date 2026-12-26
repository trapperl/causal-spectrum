"""Synthetic perceptual ambiguity, interruption and re-entry checks."""

import unittest

import numpy as np

from .belief import Belief
from .navigation import Route


GO = ("MOVE_FORWARD",)
LEFT = ("TURN_LEFT",)
RIGHT = ("TURN_RIGHT",)
QUIET = (1, 0, 0, 1, 1)
SHOUT = (1, 2, 2, 2, 2)
MASKED = (0, 0, 0, 0, 0)


def picture(level):
    view = np.full((2, 128), 8, dtype=np.int16)
    view[0, ::2], view[0, 1::2] = level - 10, level + 10
    return view


def make(levels, moves=None, sounds=None):
    route = Route([picture(x) for x in levels], moves or [GO]*len(levels))
    return Belief(route, sounds or [QUIET]*len(levels))


class BeliefTests(unittest.TestCase):
    def test_ambiguous_approaches_survive_until_a_branch(self):
        f = make([20, 70, 120, 170, 20, 70, 120, 220])
        for i, level in enumerate((20, 70, 120)):
            self.assertIs(f.update(picture(level), QUIET, GO), f)
            self.assertEqual(f.alternatives, [i, i+4])
            self.assertEqual(f.margin, 0)
            self.assertFalse(f.confident)
        # The previously tied second path can win on the very next view.
        f.update(picture(220), QUIET, GO)
        self.assertEqual(f.best, 7)
        self.assertEqual(f.alternatives, [7])
        self.assertFalse(f.confident)  # Require stability after changing place.

    def test_observed_control_changes_the_leading_hypothesis(self):
        moves = [LEFT, GO, GO, GO, RIGHT, GO]
        for actual, expected in ((LEFT, 1), (RIGHT, 5)):
            f = make([20, 90, 210, 140, 20, 90], moves)
            f.update(picture(20), QUIET, ())
            f.update(picture(90), QUIET, actual)
            self.assertEqual(f.best, expected)
            self.assertEqual(f.error, 0)
            self.assertFalse(f.confident)

    def test_audio_identifies_a_duplicate_sequence_but_missing_audio_does_not(self):
        for sound, expected in ((SHOUT, 6), (QUIET, 2), (MASKED, None)):
            f = make([20, 70, 120, 170, 20, 70, 120], sounds=[QUIET]*4 + [SHOUT]*3)
            for level in (20, 70, 120):
                f.update(picture(level), sound, GO)
            if expected is None:
                self.assertEqual(f.alternatives, [2, 6])
                self.assertFalse(f.confident)
            else:
                self.assertEqual(f.best, expected)
                self.assertTrue(f.confident)

    def test_lose_and_rejoin_away_from_prior_track(self):
        f = make([20, 40, 60, 80, 100, 120, 140, 160, 180, 200])
        for level in (20, 40, 60):
            f.update(picture(level), QUIET, GO)
        self.assertTrue(f.confident)
        for _ in range(5):
            f.update(picture(245), SHOUT, RIGHT)
            self.assertFalse(f.confident)
        for i, level in enumerate((140, 160, 180)):
            f.update(picture(level), QUIET, GO)
            self.assertEqual(f.best, 6+i)
            self.assertEqual(f.confident, i == 2)

    def test_uniform_images_do_not_localize_by_time_or_by_button_count(self):
        for wall in (np.full((2, 128), 90, dtype=np.int16), picture(90)):
            f = Belief(Route([wall]*16, [GO]*16), [QUIET]*16)
            for _ in range(50):
                f.update(wall, QUIET, GO)
                self.assertFalse(f.confident)
                self.assertGreaterEqual(len(f.alternatives), 2)
                self.assertEqual(f.alternatives[0], f.best)

    def test_short_route_and_large_values_match_reference(self):
        rng = np.random.default_rng(143)
        for n in (1, 2, 551):
            views = rng.integers(0, 256, size=(n, 2, 128), dtype=np.int16)
            route = Route(views, [GO]*n)
            f = Belief(route, [QUIET]*n)
            for image in (views[0], views[-1], 255-views[0], views[0]):
                f.update(image, SHOUT, ())
                self.assertEqual(f.error, int(route.errors(image)[f.best]))
                self.assertEqual(f._scores.dtype, np.int32)
                self.assertLessEqual(int(f._scores.max()), 134)
                self.assertIsInstance(f.best, int)
                self.assertIsInstance(f.confident, bool)
            with self.assertRaises(ValueError):
                Belief(route, [QUIET]*(n-1))


if __name__ == "__main__":
    unittest.main()
