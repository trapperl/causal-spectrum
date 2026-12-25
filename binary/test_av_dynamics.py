"""Tests for acquiring a swing model from RGB observations and controls."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import av_camera
import av_dynamics as dynamics
import bridge_rig
import free_plan


def cartesian(z):
    """Elbow and tip velocity vectors, for evaluation only."""
    angles = np.cumsum(z[:, :2], axis=1)
    rates = np.cumsum(z[:, 2:], axis=1)
    tangents = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    return np.cumsum(tangents*(rates*[.4, .3])[..., None], axis=1)


class PixelDynamics(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.camera = av_camera.fit(4021)
        fitted = dynamics.fit(cls.camera, 4016)
        cls.rig = json.loads(json.dumps(fitted, allow_nan=False))

    def test_three_frame_difference_crosses_angle_seam(self):
        # Both joint angles cross their principal branch in opposite directions.
        z = np.array([[3.10, -3.11], [3.16, -3.15], [3.24, -3.21]])
        frames = av_camera.frame(z.cumsum(axis=-1)[None])
        with patch.object(bridge_rig, 'plant', side_effect=AssertionError), \
                patch.object(av_camera, 'frame', side_effect=AssertionError):
            x, y = dynamics.examples(self.camera, frames, [[-5., 2.]])
            x2, y2 = dynamics.examples(self.camera, frames, [[1., 2.]])
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2)
        np.testing.assert_allclose(x[0, :2], [3.16-2*np.pi, -3.15+2*np.pi], atol=.001)
        np.testing.assert_allclose(x[0, 2:], [3., -2., 2.], atol=.06)
        np.testing.assert_allclose(y[0], [50., -50.], atol=4.)
        for images, actions in ((frames[:, 1:], [[1.]]), (frames, [[1.]]),
                                (frames, [[0., np.nan]])):
            with self.assertRaises(ValueError):
                dynamics.examples(self.camera, images, actions)

    def test_batching_cannot_change_training_clips(self):
        frames, commands = next(dynamics.clips(768, count=21))
        batches = list(dynamics.clips(768, count=21, batch=8))
        self.assertEqual(frames.shape, (21, 3, 64, 64, 3))
        self.assertEqual(commands.shape, (21, 2))
        self.assertTrue(np.isin(commands, free_plan.TORQUES).all())
        for i, expected in enumerate((frames, commands)):
            np.testing.assert_array_equal(np.concatenate([p[i] for p in batches]), expected)

    def test_unseen_angular_and_cartesian_velocities(self):
        rng = np.random.default_rng(67042)
        z = rng.uniform(-1., 1., (4096, 4))*[np.pi, np.pi, 10., 10.]
        u = rng.integers(-20, 21, len(z))/4
        truth = bridge_rig.plant(z, u)
        pred = bridge_rig.predict(self.rig, z, u)
        for read in (lambda a: a[:, 2:], cartesian):
            diff = read(pred)-read(truth)
            delta = read(truth)-read(z)
            axes = (0,) if diff.ndim == 2 else (0, 2)
            self.assertTrue((np.linalg.norm(diff, axis=axes) <
                             .005*np.linalg.norm(delta, axis=axes)).all())

    def test_launch_and_hold_on_rendered_pixels(self):
        self.assertLess(self.rig['residual'], .005)
        state = free_plan.DOWN.copy()
        previous = None
        for tick in range(260):
            angles = av_camera.observe(self.camera, av_camera.frame(state[:2].cumsum()))
            angles[1] -= angles[0]
            rates = (np.zeros(2) if previous is None else
                     dynamics._wrap(angles-previous)/free_plan.DT)
            request = bridge_rig.desired(self.rig, np.r_[angles, rates], tick)
            action = np.clip(np.rint(4*request)/4, -5., 5.)
            state = bridge_rig.plant(state, action)
            previous = angles
            self.assertLess(np.max(abs(np.r_[state[2:], state[2:].sum()])), 25.)
            if tick >= 159:
                tilt = np.max(abs(dynamics._wrap(state[:2].cumsum())))
                self.assertLess(tilt, .35 if tick < 210 else .08)
