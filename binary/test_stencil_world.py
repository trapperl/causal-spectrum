import unittest

import numpy as np

import scope_patches as patches
import stencil_world as world


class StencilWorld(unittest.TestCase):
    def test_draw(self):
        self.assertEqual(len(set(world.OFFSETS)), 168)
        self.assertEqual(world.draw(33), world.draw(33))
        for s in range(10):
            stencils = world.draw(s)
            self.assertEqual(len(stencils), 2)
            for offsets in stencils:
                self.assertEqual(len(offsets), 3)
                self.assertEqual(len(set(offsets)), 3)
                for dy, dx in offsets:
                    self.assertTrue(0 < max(abs(dy), abs(dx)) <= 6)

    def test_wrap_collision_wall_and_occupied_destination(self):
        # Three different source materials point to the upper left corner.
        layout = np.zeros((world.N, world.N), 'u1')
        layout[0, 2], layout[6, -4] = 1, 2
        offsets = ((2, 3), (0, -2), (-6, 4))
        x = np.zeros((2, 2, world.N, world.N), 'u1')
        x[..., -2, -3] = 1
        x[0, 1, 0, 2] = x[0, 1, 6, -4] = 1
        x[1, 0, 0, 0] = 2
        x[1, 1, 0, 0] = 1
        expected = x.copy()
        expected[0, 0, -2, -3], expected[0, 0, 0, 0] = 0, 1
        # The source behind a departing grain must wait one more tick.
        expected[1, 1, 0, 0], expected[1, 1, 2, 3] = 0, 1
        x.setflags(write=False)
        np.testing.assert_array_equal(world.step(x, layout, offsets), expected)

    def test_compare_with_108(self):
        layout = patches._field(37)
        stencils = (((1, 1), (1, 0), (1, -1)), ((1, -1), (1, 0), (1, 1)))
        batch = patches._scenes(50, 112, 4)
        for bit, offsets in enumerate(stencils):
            np.testing.assert_array_equal(world.step(batch, layout, offsets),
                                          patches._true(batch, layout, bit)[0])
        start = batch[0]
        cmds = np.random.default_rng(40).integers(2, size=32, dtype='u1')
        paths = []
        for shift in range(5):
            altered = np.roll(layout, shift, axis=0)
            p = np.empty((33, 2, world.N, world.N), 'u1')
            p[0] = start
            for t, bit in enumerate(cmds):
                for j in range(2):
                    p[t+1, j] = patches._true(p[t, j], altered, bit ^ j)[0]
            p.setflags(write=False)
            paths.append(p)
        self.assertEqual(world.score(layout, stencils, start, cmds, paths),
                         patches._score(layout, start, cmds, paths))

    def test_event_requires_all_sources_and_target(self):
        offsets = ((2, 3), (0, -2), (-6, 4))
        layout = np.zeros((world.N, world.N), 'u1')
        layout[0, 2], layout[6, -4] = 1, 2
        start = np.zeros_like(layout)
        start[-2, -3] = start[0, 2] = start[6, -4] = 1
        p = np.broadcast_to(start, (2, 2, world.N, world.N)).copy()
        cmds = np.array([1], 'u1')
        with self.assertRaises(ValueError):
            world.score(layout, (offsets, offsets), start, cmds, [p])
        for y, x in ((-2, -3), (0, 2), (6, -4), (0, 0)):
            wrong = p.copy()
            wrong[1, 1, y, x] = 2
            wrong.setflags(write=False)
            score = world.score(layout, (offsets, offsets), start, cmds, [wrong])
            self.assertEqual(score['errors'], [[0, 1]])
            self.assertEqual(score['counts'][0][3], [1, 2])
