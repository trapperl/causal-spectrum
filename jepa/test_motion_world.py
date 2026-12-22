"""Check motion conventions, composition and the two independent count gates."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from .assoc_shift import shifts
from .count_experiment import patterns
from . import motion_world as world


class MotionWorldTests(unittest.TestCase):
    def test_physical_patch_turns_and_wraparound(self):
        for d in range(4):
            x = patterns(113, d, 4)[0]
            i, j = divmod(d, 2)
            block = x.reshape(16, 16)[2+8*i:6+8*i, 2+8*j:6+8*j]
            for t, r, c in product(range(4), range(2), range(2)):
                target = np.zeros((16, 16))
                a, b = 2 + 8*(i ^ r), 2 + 8*(j ^ c)
                target[a:a+4, b:b+4] = np.rot90(block, t)
                np.testing.assert_array_equal(world.move(x, t, r, c), target.ravel())

    def test_programmed_shifts(self):
        plane = np.arange(512).reshape(256, 2)
        for index, expected in enumerate(shifts(plane)):
            np.testing.assert_array_equal(
                world.move(plane.T, 0, *divmod(index, 2)).T, expected)

    def test_group_composition_and_inverses(self):
        x = np.arange(6 * 256).reshape(3, 2, 256)
        actions = list(product(range(4), range(2), range(2)))
        for t, r, c in actions:
            y = world.move(x, t, r, c)
            np.testing.assert_array_equal(world.move(y, -t % 4, r, c), x)
            for u, v, w in actions:
                np.testing.assert_array_equal(world.move(y, u, v, w),
                                              world.move(x, (t + u) % 4, r ^ v, c ^ w))

    def test_reject_invalid_actions_and_shape(self):
        for t, r, c in [(4, 0, 0), (0, 2, 1), (0, 1, -1)]:
            with self.assertRaises(ValueError):
                world.move(np.zeros(256), t, r, c)
        with self.assertRaises(ValueError):
            world.move(np.zeros((2, 128)), 0, 0, 0)

    def test_pixel_gate_independent_of_hidden_features_and_requested_k(self):
        # Hidden observations collapse, while pixels expose three distinct groups.
        x = np.zeros((120, 2))
        pixels = np.tile(np.eye(3), (40, 1))
        with patch.object(world, 'capture', return_value=(x, pixels)):
            panel, count, strength = world.query(None, np.eye(2), 8, np.random.default_rng(7))
        self.assertEqual(panel[-2:], (1, 0.))
        self.assertEqual(count, 3)
        self.assertGreater(strength, .9)


if __name__ == '__main__':
    unittest.main()
