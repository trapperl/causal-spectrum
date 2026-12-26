"""Check the acoustic cues, sensor-only learning and recall of the original law."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import av_camera
import av_check
import av_model as av
import av_world
import bridge_rig
import listen_model as policy
import listen_world as world


ROOT = Path(__file__).resolve().parents[1]/'results/spectrum'
HEAVY = world.Rig(.82, (.45, -.55), .10)


def recordings(rig):
    site = np.array([0, 0, 1, 1])
    side = np.array([1, -1, 1, -1])
    return world.render(np.random.default_rng(509), rig, site, side, np.full(4, .7))


class Acoustics(TestCase):
    def test_coincident_sources_have_identical_packets(self):
        hit, decoy = recordings(world.Rig(.82, HEAVY.mics, .60))
        np.testing.assert_array_equal(hit[::2], decoy[::2])
        self.assertFalse(np.array_equal(hit[1::2], decoy[1::2]))

    def test_moving_microphones_reverses_the_signal(self):
        with patch.object(av_world, 'noise', return_value=np.zeros((4, 2, av.SAMPLES))):
            a = recordings(HEAVY)
            b = recordings(world.Rig(.82, HEAVY.mics[::-1], HEAVY.speaker))
        for original, moved in zip(a, b, strict=True):
            np.testing.assert_array_equal(original[:, ::-1], moved)

    def test_spatial_cues_against_fft(self):
        hit, _ = recordings(HEAVY)
        band, level, location = policy.acoustic(hit)
        np.testing.assert_array_equal(band, [0, 0, 1, 1])
        # The learner uses a positive sine projection. FFT uses negative sine.
        fft = np.fft.rfft(hit).conj()/av.SAMPLES
        left, right = fft[np.arange(4), :, [13, 13, 27, 27]].T
        np.testing.assert_allclose(level, np.hypot(abs(left), abs(right)))
        phase = np.angle(left)-np.angle(right)
        np.testing.assert_allclose(location[:, 1:], np.column_stack((np.cos(phase), np.sin(phase))))
        _, reverse_level, reverse = policy.acoustic(hit[:, ::-1])
        np.testing.assert_allclose(reverse_level, level)
        np.testing.assert_allclose(reverse, location*[-1, 1, -1])
        for bad in (hit[..., :-1], hit.astype('i2'), hit[0]):
            with self.assertRaises(ValueError):
                policy.acoustic(bad)


class Learning(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = (ROOT/'av/model.json').read_bytes()
        cls.model = json.loads(cls.original)
        cls.load = json.loads((ROOT/'identify/model.json').read_bytes())['load']
        cls.practice = world.practice(np.random.default_rng(114), HEAVY)
        cls.memory = policy.calibrate(cls.model, cls.load, *cls.practice)

    def test_same_audio_different_visual_evidence(self):
        frames, commands, sound = self.practice
        still = frames.copy()
        still[:, 3] = still[:, 2]
        # Replace only the visible continuation after the sound. The camera
        # now observes no effect for any of the original training packets.
        with patch.object(world, 'step', side_effect=AssertionError), \
             patch.object(world.identify_check, 'strike', side_effect=AssertionError):
            learned = policy.calibrate(self.model, self.load, frames, commands, sound)
            ignored = policy.calibrate(self.model, self.load, still, commands, sound)
        self.assertFalse(learned['original'] or ignored['original'])
        self.assertEqual(learned['delta'], ignored['delta'])
        self.assertEqual(learned['gain'], ignored['gain'])
        hit, fake = recordings(HEAVY)
        pair = policy.Batch(self.model, [learned, ignored])
        change = pair.hear(hit[[0, 0]])
        np.testing.assert_array_equal(pair.react, [True, False])
        self.assertGreater(np.linalg.norm(change[0]), 0)
        np.testing.assert_array_equal(change[1], 0)
        for pcm in (fake[[0, 0]], np.zeros_like(hit[:2])):
            np.testing.assert_array_equal(pair.hear(pcm), 0)
            self.assertFalse(pair.react.any())

    def test_quiet_prediction_on_held_out_clips(self):
        for mass in (.23, .82):
            rig = world.Rig(mass, HEAVY.mics, HEAVY.speaker)
            fit = world.practice(np.random.default_rng(114), rig)
            memory = policy.calibrate(self.model, self.load, *fit)
            frames, commands, _ = world.practice(np.random.default_rng(509), rig)
            x, quiet, _ = policy.observe(self.model['camera'], frames, commands)
            predicted = bridge_rig.predict(self.model['rig'], x[:, :4], x[:, 4])[:, 2:]
            error = quiet-predicted
            correction = x@np.asarray(memory['delta'])[2:].T
            self.assertLess(np.linalg.norm(error-correction), np.linalg.norm(error))

    def test_rejects_incomplete_practice(self):
        frames, commands, sounds = self.practice
        for n in (8, 12):
            with self.assertRaises(ValueError):
                policy.calibrate(self.model, self.load, frames[:n], commands[:n], sounds[:n])
        with self.assertRaises(ValueError):
            policy.calibrate(self.model, self.load, frames[:, :3], commands, sounds)
        with self.assertRaises(ValueError):
            policy.calibrate(self.model, self.load, frames, commands, sounds[:-1])

    def test_hidden_frames_and_audio_controls(self):
        hit, fake = recordings(HEAVY)
        pcm = np.stack((hit[0], fake[0]))
        silence = np.zeros_like(pcm)
        seen = np.ones(2, bool)
        frame = av_camera.frame(np.zeros((2, 2)))
        agents = [policy.Batch(self.model, [self.memory]*2, mode)
                  for mode in ('adaptive', 'muted', 'frozen')]
        with self.assertRaises(ValueError):
            agents[0].act(None, ~seen, silence)
        for agent in agents:
            agent.act(frame, seen, silence)
            # Start this test from upright, with feedback for the changed mass.
            agent.tick = policy.T
            agent.u.fill(0.)
            with patch.object(av_camera, 'observe', side_effect=AssertionError):
                agent.act(None, ~seen, pcm)
        adaptive, muted, frozen = agents
        np.testing.assert_array_equal(adaptive.react, [True, False])
        np.testing.assert_array_equal(muted.react, [False, False])
        np.testing.assert_array_equal(adaptive.estimate[1], muted.estimate[1])
        self.assertNotEqual(adaptive.u[0], muted.u[0])
        expected = av.features(pcm)@self.model['ear']['weights']
        np.testing.assert_allclose(frozen.estimate[:, 2:]-muted.estimate[:, 2:], expected)
        np.testing.assert_array_equal(adaptive.gain, frozen.gain)
        np.testing.assert_array_equal(adaptive.delta, muted.delta)

    def test_mixed_rows_match_independent_policies(self):
        hit, fake = recordings(HEAVY)
        memories = [self.memory, dict(original=True), self.memory]
        agents = [policy.Batch(self.model, [m]) for m in memories]
        batch = policy.Batch(self.model, memories)
        sound = np.stack((hit[0], hit[1], fake[0]))
        frames = self.practice[0][:3, 0]
        for mask in ([1, 1, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 1]):
            see = np.array(mask, bool)
            response = batch.act(frames[see], see, sound)
            for i, agent in enumerate(agents):
                rgb = frames[i:i+1] if see[i] else None
                single = agent.act(rgb, see[i:i+1], sound[i:i+1])
                self.assertEqual(response[i], single[0])
                self.assertEqual(batch.react[i], agent.react[0])
                np.testing.assert_allclose(batch.estimate[i], agent.estimate[0], atol=1.e-10)

    def test_recall_after_reload_matches_original_stream(self):
        first = policy.Session(self.model, self.load)
        self.assertFalse(first.practice(*self.practice))
        memory = json.loads(json.dumps(first.active, allow_nan=False))
        reloaded = policy.Session(self.model, self.load, memory)
        # A short probe on the unfamiliar rig must not erase its local fit.
        self.assertFalse(reloaded.practice(*(a[:12] for a in self.practice)))
        self.assertEqual(reloaded.active, self.memory)
        hit, _ = recordings(HEAVY)
        before = policy.Batch(self.model, [self.memory])
        after = policy.Batch(self.model, [memory])
        np.testing.assert_array_equal(before.hear(hit[:1]), after.hear(hit[:1]))
        practice = world.practice(np.random.default_rng(509), None, 12)
        with patch.object(policy, 'fit_body', side_effect=AssertionError):
            self.assertTrue(reloaded.practice(*practice))
        recalled = reloaded.active
        self.assertTrue(recalled['original'])
        self.assertEqual(self.model, json.loads(self.original))
        # av_check runs the original controller on the simulator. Feed the
        # recalled instance only the recorded sensor stream of the first lane.
        restored = policy.Batch(self.model, [recalled])
        ticks = []

        def trace(t, see, rgb, sound, estimate, state):
            frame = rgb[:1] if see[0] else None
            command = restored.act(frame, see[:1], sound[:1])
            np.testing.assert_allclose(restored.estimate, estimate[:1], atol=1.e-9)
            np.testing.assert_array_equal(command, av.command(self.model, estimate[:1], t))
            ticks.append(bool(see[0]))

        av_check.run(self.model, 4, 509, 'stereo', 20, trace)
        self.assertEqual(len(ticks), av_check.END+1)
        self.assertEqual(ticks.count(False), 20)
        self.assertEqual(self.model, json.loads(self.original))
