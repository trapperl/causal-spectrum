"""Independent impulse, acoustic calibration and sensor-only replay checks."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import av_camera
import av_model as model
import av_world as world
import bridge_rig


MODEL = Path(__file__).resolve().parents[1]/'results/spectrum/av/model.json'
SILENCE = np.zeros((2, 160), dtype=np.int8)


def principal(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class Impact(unittest.TestCase):
    def test_horizontal_impulse_from_kinetic_energy(self):
        # Assemble the mass matrix independently from translations of both
        # centers of mass, rotations around them and a point mass at the tip.
        rng = np.random.default_rng(43441)
        state = rng.uniform(-np.pi, np.pi, (64, 4))
        site, amount = np.arange(64) % 2, rng.uniform(-.2, .2, 64)
        before = state.copy()
        hit = world.strike(state, site, amount)
        np.testing.assert_array_equal(before, state)
        np.testing.assert_array_equal(hit[:, :2], before[:, :2])
        np.testing.assert_allclose(world.strike(hit, site, -amount), before, atol=1.e-14)
        for z, final, point, force in zip(before, hit, site, amount, strict=True):
            q, r = z[:2]
            a, b = .4, .3
            first, second = np.array([1., 0.]), np.array([1., 1.])
            elbow = a*np.outer([np.cos(q), np.sin(q)], first)
            end = b*np.outer([np.cos(q+r), np.sin(q+r)], second)
            mid, tip = elbow+.5*end, elbow+end
            mass = .25*elbow.T@elbow+a*a/12*np.outer(first, first)
            mass += .65*(mid.T@mid+b*b/12*np.outer(second, second))+.45*tip.T@tip
            np.testing.assert_allclose(mass@(final[2:]-z[2:]),
                                       (elbow, tip)[point][0]*force, atol=1.e-14)

    def test_acoustic_bands_and_mute(self):
        # The two resonance frequencies fall on FFT bins 13 and 27.
        t = np.arange(160)/8000
        sounds = np.rint([61*np.cos(2*np.pi*650*t), 83*np.sin(2*np.pi*1350*t)]).astype('i1')
        levels = abs(np.fft.rfft(sounds)[:, [13, 27]])/160
        contrast = model.features(sounds)
        np.testing.assert_allclose(contrast, levels[0]-levels[1])
        np.testing.assert_allclose(model.features(sounds[::-1]), -contrast)
        np.testing.assert_array_equal(model.features(sounds[[0, 0]]), [0, 0])
        np.testing.assert_array_equal(model.features(SILENCE), [0, 0])
        for invalid in (sounds.T, sounds[:, :-1], sounds.astype(float)):
            with self.assertRaises(ValueError):
                model.features(invalid)

    def test_camera_targets_wrap_in_both_joint_coordinates(self):
        rng = np.random.default_rng(7456)
        rows = np.arange(128)
        sounds = world.knock(rng, rows % 2, np.where(rows % 4 < 2, 1, -1), rng.random(len(rows)))
        weights = np.array([[.04, -.05], [-.08, .05]])
        change = model.features(sounds)@weights*.02
        angles = np.full_like(change, np.pi-.001)
        quiet = principal(angles.cumsum(axis=1))
        hit = principal((angles+change).cumsum(axis=1))
        fit = model.fit_ear(sounds, quiet, hit)
        np.testing.assert_allclose(fit['weights'], weights, atol=1.e-12)


class SensorControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(MODEL.read_bytes())

    def test_training_needs_sensor_evidence(self):
        # Supplying identical visual observations removes the target even
        # though the true simulated impulses are still present.
        camera = self.model['camera']
        with patch.object(av_camera, 'observe', return_value=np.zeros((64, 2))):
            no_motion = world.fit_audio(camera, 17207, 64)
        with patch.object(world, 'knock', return_value=np.tile(SILENCE, (64, 1, 1))):
            no_audio = world.fit_audio(camera, 17207, 64)
        for result in no_motion, no_audio:
            np.testing.assert_array_equal(result['weights'], np.zeros((2, 2)))

    def test_unseen_knocks_on_both_links(self):
        rng = np.random.default_rng(4812)
        n = 256
        site = np.arange(n) % 2
        side = np.where(np.arange(n) % 4 < 2, -1, 1)
        strength = rng.random(n)
        sound = world.knock(rng, site, side, strength)
        z = rng.uniform(-1, 1, (n, 4))*[.03, .03, .1, .1]
        u = rng.uniform(-.5, .5, n)
        actual = bridge_rig.plant(world.strike(z, site, world.impulse(site, side, strength)), u)
        predicted = bridge_rig.predict(self.model['rig'], z, u)
        stereo = model.correct(self.model, predicted, sound)
        swapped = model.correct(self.model, predicted, sound[:, ::-1])
        silent = model.correct(self.model, predicted, np.zeros_like(sound))
        np.testing.assert_array_equal(silent, predicted)
        np.testing.assert_allclose(swapped+stereo, 2*silent, atol=1.e-14)
        for i in (0, 1):
            def error(estimate):
                return np.linalg.norm((actual-estimate)[site == i, 2:])
            self.assertLess(error(stereo), .15*error(silent))
            self.assertGreater(error(swapped), error(silent))

    def test_returning_frame_uses_wrapped_innovation(self):
        # Rows 0 and 2 see the same pose across the angular seam. Only row
        # 0 is returning from darkness. Row 1 has no corresponding image.
        z = np.tile([np.pi-.01, -.08, .2, -.3], (3, 1))
        frame = av_camera.frame([-np.pi+.01, -np.pi-.04])
        seen = av_camera.observe(self.model['camera'], frame)
        delta = principal(np.array([seen[0], seen[1]-seen[0]])-z[0, :2])
        self.assertLess(np.max(abs(delta)), .04)
        updated = model.correct(self.model, z, np.tile(SILENCE, (3, 1, 1)),
                                np.stack([frame, frame]), np.array([True, False, True]),
                                np.array([True, False, False]))
        np.testing.assert_array_equal(updated[1], z[1])
        for row, gain in ((0, .12), (2, .88)):
            np.testing.assert_allclose(updated[row, :2]-z[row, :2], .82*delta)
            np.testing.assert_allclose(updated[row, 2:]-z[row, 2:], gain*delta/.02)

    def test_replay_from_images_and_audio_alone(self):
        controller = model.Controller.load(MODEL)
        with self.assertRaises(ValueError):
            controller.act(None, SILENCE)
        state = np.array([np.pi, 0., 0., 0.])
        knock = world.knock(np.random.default_rng(22867), np.array([0]),
                            np.array([1]), np.array([.5]))[0]
        log = []
        for t in range(360):
            frame = None if 210 <= t < 222 else av_camera.frame(model.absolute(state))
            sound = knock if t == 212 else SILENCE
            u = controller.act(frame, sound)
            log.append((frame, sound, u, controller.estimate.copy()))
            # This impulse cannot affect the decision at tick 211.
            if t == 211:
                state = world.strike(state, 0, .165)
            state = bridge_rig.plant(state, u)
            self.assertLessEqual(max(abs(state[2]), abs(state[3]), abs(state[2:].sum())), 25)
            if t >= 159:
                self.assertLessEqual(max(abs(principal(model.absolute(state)))),
                                     .35 if t < 310 else .08)

        with (patch.object(bridge_rig, 'plant', side_effect=AssertionError),
              patch.object(bridge_rig, '_bench', side_effect=AssertionError),
              patch.object(av_camera, 'frame', side_effect=AssertionError),
              patch.object(world, 'strike', side_effect=AssertionError)):
            replay, muted = model.Controller.load(MODEL), model.Controller.load(MODEL)
            for t, (image, sound, action, estimate) in enumerate(log):
                self.assertEqual(replay.act(image, sound), action)
                np.testing.assert_array_equal(replay.estimate, estimate)
                if t <= 212:
                    alternative = muted.act(image, SILENCE)
                    if t < 212:
                        self.assertEqual(alternative, action)
                    else:
                        self.assertNotEqual(alternative, action)
