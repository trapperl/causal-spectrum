"""Independent timing, causality and saved-score audits for Gravity Lab."""
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

import av_model
import av_world
import gravity_build
import gravity_check as lab
import pend_discover
from trio_arm import NOMINAL


def when(series, start, stop, condition, length=1):
    count = 0
    for t in range(start, stop):
        count = count+1 if condition(series[t]) else 0
        if count == length:
            return t-start+1
    return -1


class Timing(TestCase):
    def test_no_early_late_or_incomplete_confirmation(self):
        mask = np.ones((15, 4), bool)
        mask[6, 1] = False
        mask[9, 2] = False
        mask[10, 3] = False
        np.testing.assert_array_equal(lab.first(mask, np.array([4, 4, 5, 6]), 12, 5),
                                      [5, 8, -1, -1])
        np.testing.assert_array_equal(lab.first(mask, 6, np.array([7, 7, 6, 9])), [1, -1, -1, 1])

    def test_boundaries(self):
        states = np.array([[.2, .16, 0, 0], [-.1, .1, 0, 0], [0, 0, 16, 10],
                           [2*np.pi, -.079, -24, 25]])
        for tick, expected in [(159, [0, 0, 1, 0]), (160, [2, 0, 1, 0]),
                               (650, [2, 0, 1, 0]), (651, [2, 3, 1, 0])]:
            np.testing.assert_array_equal(lab.judge(states, tick)[1], expected)

    def test_no_switch_cue_in_audio_commands_or_previous_frames(self):
        # Match the first changed frame's incoming command. It was chosen
        # from the last unchanged image. Audio stays silent until a later hit.
        logs = []
        for arm in ('normal', 'reverse'):
            sounds = []
            def record(t, images, audio, agent):
                if np.any(audio):
                    sounds.append(t)
            s, log, *_ = lab.run(json.loads(lab.MODEL.read_bytes()), arm, 1, 82912, record)
            self.assertEqual(sounds, [s.hit[0]])
            logs.append(log[:, 0])
        t = s.change[0]
        np.testing.assert_array_equal(logs[0][:t], logs[1][:t])
        self.assertEqual(logs[0][t, 7], logs[1][t, 7])
        self.assertNotEqual(logs[0][t, 8], logs[1][t, 8])

    def test_frozen_without_taps_matches_av_controller(self):
        model = json.loads(lab.MODEL.read_bytes())
        original = av_model.Controller(model)
        commands = []
        def replay(t, frames, sound, agent):
            commands.append(original.act(frames[0], sound[0]))
        s, log, causes, last, reason = lab.run(model, 'original', 1, 9108, replay)
        np.testing.assert_array_equal(log[1:last[0]+1, 0, 7], commands[:last[0]])


class Saved(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = json.loads((gravity_build.OUT/'scores.json').read_bytes())
        cls.rows = cls.book['rows']
        cls.replay = json.loads((gravity_build.OUT/'replay.json').read_bytes())['runs']

    def test_population(self):
        self.assertEqual(self.book['sha256'], sha256(lab.MODEL.read_bytes()).hexdigest())
        self.assertEqual((self.book['n'], self.book['seed']), (lab.N, lab.SEED))
        self.assertEqual(self.rows.keys(), lab.ARMS.keys())
        for name, row in self.rows.items():
            for values in row.values():
                self.assertEqual(len(values), lab.N)
            for i in range(lab.N):
                if not row['fail'][i]:
                    self.assertEqual(row['end'][i], lab.END)
                if row['retained'][i]:
                    self.assertTrue(row['known'][i] and row['recovered'][i])
                    self.assertEqual(row['fail'][i], 0)
                    self.assertGreaterEqual(row['recall'][i], 5)
                    self.assertGreaterEqual(row['match'][i], 5)
                if row['match'][i] > 0:
                    self.assertLess(row['match'][i], self.book['schedule']['back'][i]
                                    -self.book['schedule']['change'][i]+1)

    def test_replay_physics_and_timings(self):
        s = lab.setup(lab.N, lab.SEED)
        start, back, hit = int(s.change[0]), int(s.back[0]), int(s.hit[0])
        arms = [('reverse', 'frozen'), ('normal', 'normal_frozen'), ('partial', 'partial_frozen')]
        for run, pair in zip(self.replay, arms, strict=True):
            ratio = lab.field(s, lab.ARMS[pair[0]][1])[0]
            for key, name in zip(('adaptive', 'frozen'), pair, strict=True):
                data = np.asarray(run[key])
                ticks = np.arange(len(data))
                g = np.where((ticks >= start) & (ticks < back), ratio, 1.)
                row = self.rows[name]
                self.assertEqual(row['end'][0]+1, len(data))
                np.testing.assert_allclose(g, data[:, 8], atol=1.e-8)
                np.testing.assert_allclose(s.initial[0], data[0, :4], atol=1.e-8)
                before = data[:-1, :4].copy()
                if hit < len(data):
                    before[hit-1] = av_world.strike(before[hit-1], s.site[0], s.force[0])
                expected = pend_discover.step(NOMINAL, pend_discover.LENGTHS,
                                               before, data[1:, 7], g[1:]*9.81)
                np.testing.assert_allclose(data[1:, :4], expected, atol=2.e-7)
                angles = np.cumsum(data[160:, :2], axis=1)
                peak = abs(np.arctan2(np.sin(angles), np.cos(angles))).max()
                self.assertAlmostEqual(np.rad2deg(peak), row['peak'][0], places=4)
                x = data[:, 6]
                stop = min(back, len(data))
                self.assertEqual(when(x, start, stop, lambda v: v < 0), row['flip'][0])
                self.assertEqual(when(x, start, stop, lambda v: abs(v-ratio) <= .15, 5),
                                 row['match'][0])
                if row['known'][0]:
                    self.assertEqual(when(x, back, min(hit, len(data)), lambda v: v == 1., 5),
                                     row['recall'][0])
