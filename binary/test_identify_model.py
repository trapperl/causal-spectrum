"""Check causal decisions and control math independently of the scoring harness."""
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import av_camera
import av_model
import av_world
import bridge_rig
import identify_load
import identify_model as model
import pend_discover
from trio_arm import NOMINAL


BASE = Path(__file__).resolve().parents[1]/'results/spectrum/av/model.json'


def riccati(matrix):
    """Evaluate the cost of each closed-loop step directly."""
    a, b = matrix[:, :4], matrix[:, 4]
    q = np.diag([60., 35., .8, .6])
    p = q
    for _ in range(141):
        k = -(b@p@a)/(.03+b@p@b)
        closed = a+np.outer(b, k)
        p = q+closed.T@p@closed+.03*np.outer(k, k)
    return k


class Identification(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkpoint = json.loads(BASE.read_bytes())
        cls.calibration = identify_load.fit(cls.checkpoint)
        cls.original = deepcopy(cls.calibration)
        cls.bank = model.Bank(cls.checkpoint, cls.calibration)
        cls.start, cls.back, cls.hit = 224, 372, 493
        n = 6
        rng = np.random.default_rng(37519)
        controller = model.Batch(cls.checkpoint, cls.bank, n, probe='selected')
        # Six initially indistinguishable streams. The only indication of
        # each altered law will come from the way the rig moves on camera.
        bodies = np.tile(NOMINAL, (n, 1))
        bodies[3, 1:] *= 2.1
        bodies[4:, 0] = [.91, .19]
        gravity = 9.81*np.array([1., -1., 1., 1., 1., 1.])
        motor = np.array([1., 1., .68, 1., 1., 1.])
        z = np.tile([np.pi, 0., 0., 0.], (n, 1))
        sound = np.zeros((n, 2, 160), 'i1')
        knock = av_world.knock(rng, np.array([1]), np.array([1]), np.array([.4]))
        actions, kinds, estimates, taps, offsets, cls.tape = [], [], [], [], [], []
        for t in range(564):
            images = av_camera.frame(z[:, :2].cumsum(1)+rng.normal(size=2)*.0003)
            if t == cls.hit:
                sound[:] = knock
            u = controller.act(images, sound)
            cls.tape.append((images[4:5].copy(), sound[4:5].copy()))
            sound.fill(0)
            actions.append(u.copy())
            estimates.append(controller.estimate.copy())
            kinds.append(controller.tracker.kind.copy())
            offsets.append(controller.tracker.offset.copy())
            taps.append(controller.tap.copy())
            if t+1 == cls.hit:
                z = av_world.strike(z, 1, .045+.085*.4)
            if cls.start <= t+1 < cls.back:
                z = pend_discover.step(bodies, pend_discover.LENGTHS, z, u*motor, gravity)
            else:
                z = pend_discover.step(NOMINAL, pend_discover.LENGTHS, z, u)
        cls.u, cls.kinds, cls.z, cls.taps, cls.offsets = map(
            np.array, (actions, kinds, estimates, taps, offsets))

    def test_equal_histories_and_return_to_original(self):
        np.testing.assert_array_equal(np.ptp(self.u[:self.start], axis=1), 0.)
        np.testing.assert_array_equal(self.kinds[:self.start], model.NORMAL)
        expected = [model.NORMAL, model.FIELD, model.MOTOR, model.DRAG, model.HEAVY, model.LIGHT]
        late = self.kinds[self.back-35:self.back]
        np.testing.assert_array_equal(late, np.broadcast_to(expected, late.shape))
        np.testing.assert_array_equal(self.kinds[self.back+90:], model.NORMAL)
        np.testing.assert_array_equal(self.offsets[self.back+90:], 0.)
        ticks = np.arange(self.back+90, len(self.z))
        normal = av_model.command(self.checkpoint, self.z[ticks], 160)
        unprobed = self.taps[ticks] == 0.
        np.testing.assert_array_equal(normal[unprobed], self.u[ticks][unprobed])
        self.assertEqual(self.checkpoint, json.loads(BASE.read_bytes()))
        self.assertEqual(self.calibration, self.original)

    def test_replay_pixels_and_stereo_in_isolation(self):
        # Replay just the heavy row with a fresh policy and no private labels.
        with (patch.object(bridge_rig, 'plant', side_effect=AssertionError),
              patch.object(bridge_rig, '_bench', side_effect=AssertionError),
              patch.object(pend_discover, 'step', side_effect=AssertionError),
              patch.object(av_camera, 'frame', side_effect=AssertionError),
              patch.object(av_world, 'strike', side_effect=AssertionError)):
            bank = model.Bank(self.checkpoint, self.calibration)
            agent = model.Batch(self.checkpoint, bank, 1, probe='selected')
            for t, (frame, audio) in enumerate(self.tape):
                self.assertEqual(agent.act(frame, audio)[0], self.u[t, 4])
                self.assertEqual(agent.tracker.kind[0], self.kinds[t, 4])
                self.assertAlmostEqual(agent.tracker.offset[0], self.offsets[t, 4], places=8)
                np.testing.assert_allclose(agent.estimate[0], self.z[t, 4], atol=1.e-9)
                self.assertEqual(agent.tap[0], self.taps[t, 4])

    def test_swing_handoff(self):
        original = av_model.Controller(self.checkpoint)
        for t, (frame, audio) in enumerate(self.tape[:168]):
            self.assertEqual(original.act(frame[0], audio[0]), self.u[t, 4])
            np.testing.assert_allclose(original.estimate, self.z[t, 4], atol=1.e-9)
        np.testing.assert_array_equal(self.taps[:168], 0.)

    def test_stationary_stream_cannot_imply_change_or_recall(self):
        tracker = model.Tracker(self.bank, 6)
        tracker.kind[:] = np.arange(6)
        initial = np.array([0., -2., -.3, 1., .8, .8])
        tracker.offset[:] = initial
        for _ in range(120):
            tracker.observe(np.zeros((6, 2)), np.zeros(6), self.checkpoint['rig'])
        np.testing.assert_array_equal(tracker.kind, np.arange(6))
        np.testing.assert_array_equal(tracker.offset, initial)

    def test_complete_probe_blocks_keep_the_declared_budget(self):
        # The active diagnosis can change partway through a block. Tap
        # allocation must not restart then and charge the block twice.
        blocks = self.taps[168:].reshape(-1, 12, self.taps.shape[1])
        np.testing.assert_array_equal((blocks**2).sum(1), 1.5**2)
        self.assertGreater(len(np.unique(abs(blocks.transpose(0, 2, 1).reshape(-1, 12)), axis=0)), 1)
        for mode, budget in [('fixed', 1.5**2), ('none', 0.)]:
            agent = model.Batch(self.checkpoint, self.bank, 1, probe=mode)
            taps = []
            for frame, sound in self.tape[:192]:
                agent.act(frame, sound)
                taps.append(agent.tap[0])
            np.testing.assert_array_equal(np.sum(np.square(taps[168:]).reshape(-1, 12), 1), budget)

    def test_grid_gains_and_midpoints(self):
        bank = self.bank
        kinds = np.array([model.FIELD, model.MOTOR, model.DRAG, model.HEAVY, model.LIGHT])
        offsets = np.array([-2., -.3, 1.1, .85, .70])
        def at(values):
            return np.array([riccati(bank.base+scale*bank.delta[key])
                             for key, scale in zip(kinds, values, strict=True)])
        expected = at(offsets)
        np.testing.assert_allclose(bank.feedback(kinds, offsets), expected, atol=1.e-9)
        np.testing.assert_allclose(bank.feedback(kinds, offsets+.025),
                                   .5*(expected+at(offsets+.05)), atol=1.e-9)
        np.testing.assert_array_equal(bank.feedback(np.array([model.NORMAL]), np.zeros(1))[0],
                                      self.checkpoint['rig']['gain'][-1])

    def test_precision_of_frame_residuals(self):
        # Differentiate residuals from a sequence of independent angular
        # readout errors to obtain the full correlated covariance.
        width = 8
        poses = np.eye(2*(width+2)).reshape(-1, width+2, 2)
        poses[:, :, 1] -= poses[:, :, 0]
        x = np.concatenate([poses[:, 1:-1], np.diff(poses[:, :-1], axis=1)/.02], axis=2)
        miss = poses[:, 2:]-x@self.bank.base[:2, :4].T
        errors = miss.cumsum(-1).reshape(len(x), -1)
        covariance = errors.T@errors+.001*np.eye(2*width)
        np.testing.assert_allclose(model.precision(self.bank.base, width)@covariance,
                                   np.eye(2*width), atol=1.e-10)
