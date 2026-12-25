"""Independent sensor replay and identification checks for the changing field."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import av_camera
import av_model
import av_world
import bridge_rig
import gravity_model as policy
import pend_discover
import trio_arm


MODEL = Path(__file__).resolve().parents[1]/'results/spectrum/av/model.json'


class Identification(unittest.TestCase):
    def test_force_motor_drag_or_no_change(self):
        # Same initial pose, commands and camera jitter. Only the rig
        # knows that one motor is weak and another body has more drag.
        model = json.loads(MODEL.read_bytes())
        tracker = policy.Tracker(model['rig'], 4)
        rng = np.random.default_rng(583132)
        params = np.tile(trio_arm.NOMINAL, (4, 1))
        params[3, 1:] *= 1.8
        fields = np.array([1., -.7, 1., 1.])
        z = np.tile([.3, -.42, .8, -.55], (4, 1))
        command = np.zeros(4)
        for t in range(25):
            angles = z[:, :2].cumsum(1)+.0003*rng.normal(size=2)
            pose = av_camera.observe(model['camera'], av_camera.frame(angles))
            tracker.observe(av_model.joints(pose), command)
            if t >= 15:
                np.testing.assert_array_equal(tracker.cause, [0, 1, 2, 3])
                np.testing.assert_allclose(tracker.scale, fields, atol=.05)
            command = np.full(4, rng.integers(-20, 21)/4)
            applied = command*[1., 1., .5, 1.]
            z = pend_discover.step(params, pend_discover.LENGTHS, z, applied, 9.81*fields)

    def test_no_evidence_at_vertical(self):
        rig = json.loads(MODEL.read_bytes())['rig']
        tracker = policy.Tracker(rig, 2)
        tracker.scale[:] = [1., -1.]
        for _ in range(100):
            tracker.observe(np.zeros((2, 2)), np.zeros(2))
            # Neither a reversal nor a return can be inferred here.
            np.testing.assert_array_equal(tracker.scale, [1., -1.])

    def test_motor_grid_including_halfway_ties(self):
        legal = np.arange(-20, 21)/4.
        halfway = (legal[:-1]+legal[1:])/2
        offsets = np.array([-1., -.5, 0., .5, 1.])/8192
        requests = np.r_[[-10., 10.], (halfway[:, None]+offsets).ravel()]
        fixed = np.floor(requests*8192+.5)
        expected = legal[abs(fixed[:, None]-8192*legal).argmin(axis=1)]
        np.testing.assert_array_equal(policy.grid(requests), expected)


class VisualControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Paired, previously unseen changes including lower and higher
        # magnitudes. The last lane gets a silent physical hit instead.
        cls.fields = np.array([1., -.60, -1., -1.25, .55, 1.55, 1.])
        n = len(cls.fields)
        cls.model = json.loads(MODEL.read_bytes())
        cls.agent = policy.Batch(cls.model, n, probe=1.5)
        cls.switch, cls.back = 231, 386
        rng = np.random.default_rng(432727)
        z = np.tile([np.pi, 0., 0., 0.], (n, 1))
        scales, torques, estimates, tilts, tape = [], [], [], [], []
        for tick in range(530):
            angles = z[:, :2].cumsum(1)
            tilts.append(abs(np.arctan2(np.sin(angles), np.cos(angles))).max(axis=1))
            frames = av_camera.frame(angles+.0003*rng.normal(size=2))
            u = cls.agent.act(frames)
            tape.append(frames[2:3].copy())
            torques.append(u.copy())
            scales.append(cls.agent.scale.copy())
            estimates.append(cls.agent.estimate.copy())
            # Any change applied here can only be seen in the next frame.
            if tick+1 == cls.switch:
                z[-1] = av_world.strike(z[-1], 1, .065)
            field = cls.fields if cls.switch <= tick+1 < cls.back else 1.
            z = pend_discover.step(trio_arm.NOMINAL, pend_discover.LENGTHS, z, u, 9.81*field)
        cls.tape = tape
        cls.u, cls.scale, cls.est, cls.tilt = map(np.array, (torques, scales, estimates, tilts))

    def test_only_changes_after_visual_evidence(self):
        np.testing.assert_array_equal(self.scale[:self.switch], 1.)
        np.testing.assert_array_equal(np.ptp(self.u[:self.switch], axis=1), 0.)
        np.testing.assert_array_equal(self.scale[:, [0, -1]], 1.)
        self.assertGreater(self.tilt[self.switch:, -1].max(), .04)

    def test_signed_magnitude_from_pixels(self):
        mid = self.scale[self.switch+80:self.back]
        np.testing.assert_allclose(np.median(mid, axis=0), self.fields, atol=.12)
        self.assertLess(self.tilt[160:].max(), .35)
        self.assertLess(self.tilt[-50:].max(), .08)

    def test_normal_skill_survives_the_return(self):
        np.testing.assert_array_equal(self.scale[self.back+75:], 1.)
        original = json.loads(MODEL.read_bytes())
        self.assertEqual(self.model, original)
        # At ordinary non-probing ticks compare with the original motor
        # selector evaluated at precisely the same perceived states.
        ticks = np.arange(self.back+75, len(self.u))
        ticks = ticks[ticks % 12 != 0]
        expected = av_model.command(original, self.est[ticks], 160)
        np.testing.assert_array_equal(self.u[ticks], expected)

    def test_single_lane_replay_without_simulator_or_schedule(self):
        with (patch.object(bridge_rig, '_bench', side_effect=AssertionError),
              patch.object(bridge_rig, 'plant', side_effect=AssertionError),
              patch.object(pend_discover, 'step', side_effect=AssertionError),
              patch.object(av_camera, 'frame', side_effect=AssertionError),
              patch.object(av_world, 'strike', side_effect=AssertionError)):
            replay = policy.Batch(json.loads(MODEL.read_bytes()), 1, probe=1.5)
            for t, frame in enumerate(self.tape):
                self.assertEqual(replay.act(frame)[0], self.u[t, 2])
                self.assertAlmostEqual(replay.scale[0], self.scale[t, 2], places=8)
                np.testing.assert_allclose(replay.estimate[0], self.est[t, 2], atol=1.e-9)


if __name__ == '__main__':
    unittest.main()
