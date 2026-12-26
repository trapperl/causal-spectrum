"""Synthetic RGB tests. No simulator, trajectory labels or game assets."""

import unittest

import numpy as np

from .odometry import FULL_TURN, Odometry, RUN, STRAFE, WALK


def picture():
    cells = np.random.default_rng(142).integers(16, 190, (60, 80), dtype=np.uint8)
    return cells.repeat(4, 0).repeat(4, 1)[:, :, None].repeat(3, 2)


def pose(odom):
    return odom.x, odom.y, odom.heading


class OdometryTests(unittest.TestCase):
    def setUp(self):
        self.rgb = picture()
        self.odom = Odometry()
        self.odom.update(self.rgb, ())

    def test_previous_controls_are_applied_once_in_world_coordinates(self):
        self.assertEqual(pose(self.odom), (0, 0, 0))
        for heading, direction in ((0, (1, 0)), (64, (0, 1)), (128, (-1, 0)), (192, (0, -1))):
            for key, sign in (("MOVE_FORWARD", 1), ("MOVE_BACKWARD", -1)):
                with self.subTest(heading=heading, key=key):
                    odom = Odometry()
                    odom.update(self.rgb, ())
                    odom.correct(0, 0, heading)
                    for i in range(1, 6):
                        odom.update(np.roll(self.rgb, 4*i, axis=1), (key,))
                    dx, dy = direction
                    self.assertEqual(odom.heading, heading)
                    self.assertEqual(dx*odom.y - dy*odom.x, 0)
                    self.assertLessEqual(abs(sign*(dx*odom.x + dy*odom.y) - 5*WALK), 3)

    def test_speed_diagonal_strafe_modifier_and_opposed_keys(self):
        next_frame = np.roll(self.rgb, 12, 1)
        for keys, x, y in ((("MOVE_LEFT",), 0, -STRAFE),
                           (("MOVE_RIGHT", "MOVE_FORWARD"), WALK, STRAFE),
                           (("STRAFE", "TURN_RIGHT"), 0, STRAFE),
                           (("SPEED", "MOVE_FORWARD"), RUN, 0),
                           (("MOVE_LEFT", "MOVE_RIGHT", "TURN_LEFT", "TURN_RIGHT"), 0, 0),
                           (("ATTACK", "USE"), 0, 0)):
            with self.subTest(keys=keys):
                odom = Odometry()
                odom.update(self.rgb, ())
                odom.update(next_frame, keys)
                self.assertEqual(odom.heading, 0)
                self.assertLessEqual(abs(odom.x - x), abs(x) // 8 + 1)
                self.assertLessEqual(abs(odom.y - y), abs(y) // 8 + 1)

    def test_wall_flash_small_sprite_and_status_bar_do_not_advance(self):
        active = self.rgb.copy()
        active[:16, :20] = 255
        active[144:] = 255
        for frame in (self.rgb, active, self.rgb, self.rgb + 32, self.rgb):
            self.odom.update(frame, ("MOVE_FORWARD", "SPEED"))
        self.assertEqual(pose(self.odom), (0, 0, 0))

    def test_turn_accelerates_wraps_and_resets_even_at_a_wall(self):
        self.odom.correct(2, 3, -2)
        for expected in (4, 13, 23):
            self.odom.update(self.rgb, ("TURN_RIGHT",))
            self.assertEqual(pose(self.odom), (2, 3, expected))
        self.odom.update(self.rgb, ("TURN_LEFT",))
        self.assertEqual(self.odom.heading, 17)
        self.odom.update(self.rgb, ())
        for expected in (11, 251, 231):
            self.odom.update(self.rgb, ("TURN_LEFT", "SPEED"))
            self.assertEqual(pose(self.odom), (2, 3, expected))

    def test_coherent_shift_refines_yaw_only_when_turning(self):
        # A right turn moves the image left. Near the center, four pixels
        # correspond to about one heading unit.
        for sign, button in ((1, "TURN_RIGHT"), (-1, "TURN_LEFT")):
            odom = Odometry()
            odom.update(self.rgb, ())
            shifted = np.roll(self.rgb, -4*8*sign, axis=1)
            odom.update(shifted, (button,))
            self.assertEqual(pose(odom), (0, 0, (sign*8) % FULL_TURN))
            self.odom.update(shifted, ())
            self.assertEqual(pose(self.odom), (0, 0, 0))

    def test_rotation_at_a_wall_does_not_look_like_a_full_step(self):
        # Reproject vertical stripes with tan(yaw) = 7/40 and no translation.
        # The wall covers the view even as the player pushes against it.
        def stripes(columns):
            light = ((columns * 20) % 180 + 32).astype(np.uint8)
            return light.repeat(4, 0).repeat(4, 1)[:, :, None].repeat(3, 2)

        _, x = np.mgrid[0:60, -40:40]
        depth = 40*40 - x*7
        source = (40 * (40*x + 40*7) + depth // 2) // depth
        odom = Odometry()
        odom.update(stripes(x), ())
        odom.update(stripes(source), ("TURN_RIGHT", "MOVE_FORWARD"))
        self.assertEqual(odom.heading, 7)
        self.assertLessEqual(abs(odom.x) + abs(odom.y), 2)

    def test_correction_and_blocking_stop_residual_drift(self):
        frames = [np.roll(self.rgb, i * 4, axis=1) for i in range(1, 5)]
        self.odom.update(frames[0], ("MOVE_FORWARD",))
        x = self.odom.x
        self.odom.update(frames[1], ())
        self.assertTrue(0 < self.odom.x - x < WALK // 2)
        self.odom.update(frames[2], ("MOVE_FORWARD",))
        self.odom.correct(-5, 7, FULL_TURN + 64)
        self.odom.update(frames[3], ())
        self.assertEqual(pose(self.odom), (-5, 7, 64))
        self.odom.update(self.rgb, ("MOVE_FORWARD",))
        moved = pose(self.odom)
        self.assertGreater(self.odom.y, 7)
        self.odom.update(self.rgb, ("MOVE_FORWARD",))
        self.odom.update(frames[0], ())
        self.assertEqual(pose(self.odom), moved)

    def test_reused_frame_buffer_and_replay(self):
        def run():
            odom = Odometry()
            frame = self.rgb.copy()
            odom.update(frame, ())
            poses = []
            for i in range(1, 12):
                frame[:] = np.roll(self.rgb, i * 4, axis=1)
                odom.update(frame, ("TURN_RIGHT", "MOVE_FORWARD"))
                poses.append(pose(odom))
            return poses
        trajectory = run()
        self.assertEqual(trajectory, run())
        self.assertGreater(trajectory[0][0], 0)
        self.assertGreater(trajectory[0][1], 0)
        self.assertTrue(all(type(v) is int for p in trajectory for v in p))


if __name__ == "__main__":
    unittest.main()
