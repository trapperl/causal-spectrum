"""012 checks of information boundaries, system identification and score accounting."""
import json
from pathlib import Path
import unittest

import numpy as np

import glide_model as gm
import glide_plan as plan
import glide_scene as env
import glide_experiment as ex
import glide_vision as vision


def training(base=1398600, n=4):
    mechanics, after, field = env.machines(base, n)
    commands = env.stream(base, 2).integers(5, size=(n, ex.DISCOVERY))
    pos = env.movie(mechanics, env.start(base, n, 3), commands)
    bg = vision.scene(base, n)
    frames = vision.render(bg, pos, env.stream(base, 4))
    return frames, commands, mechanics, after, field, bg


class MotionTests(unittest.TestCase):
    def test_pixel_fit_discovers_hidden_mechanics(self):
        images, actions, physical, _, field, _ = training()
        fitted = gm.fit(images, actions)
        np.testing.assert_array_equal(fitted['spatial'], field)
        for key, sl in [('drift', 0), ('inertia', slice(1, 3)), ('motor', slice(3, 5)),
                        ('current', slice(5, 9))]:
            np.testing.assert_allclose(fitted['weights'][:, sl], physical[key], atol=.04)
        # A calendar without the right actions must not recover the true motor.
        other = gm.fit(images, np.roll(actions, 1, axis=1))
        self.assertGreater(np.abs(other['weights'][:, 3:5] - physical['motor']).mean(), .25)

    def test_embedded_json_and_public_controller_replay(self):
        images, actions, before, after, _, bg = training()
        tape = {}
        learned = gm.fit(images, actions)
        ex.control(1398600, before, after, bg, learned, {}, trace=tape)
        obj = json.loads(json.dumps(gm.export(learned)))
        self.assertEqual(set(obj), {'format', 'detector', 'weights', 'spatial'})
        restored = gm.load(obj)
        state = env.start(1398600, 4, 12)
        warm = env.movie(before, state, np.zeros((4, 1), int))
        goals = np.tile(tape['goal'], (4, 1))
        pixels = vision.render(bg, np.concatenate((warm, goals[:, None]), 1), env.stream(1398600, 15))
        pilot = gm.Pilot(restored, pixels[0, :2], pixels[0, 2])
        for step in tape['runs']['adaptive']:
            # No state, reward, current mechanism or change signal enters the pilot.
            self.assertEqual(pilot.choose(), step['command'])
            pilot.update(step['command'], step['image'])
            np.testing.assert_allclose(pilot.state['pos'][0], step['estimate'], atol=1e-8)
        with self.assertRaises(ValueError):
            gm.load(dict(obj, weights=[[0, 1]]))
        with self.assertRaises(ValueError):
            gm.Pilot(restored, pixels[0, :2], restored['detector']['background'][0])

    def test_no_evidence_from_coasting_or_missing_frames(self):
        w = np.zeros((3, 9, 2))
        w[:, 3:5] = np.eye(2)
        state = gm.initialize(w, np.zeros((3, 2, 2)), np.ones((3, 2), bool))
        # First world coasts. Second has no observations. Third receives a
        # quarter-turn in response to command 1, twice, without any switch flag.
        for t in (1, 2):
            y = np.array([[2*t, 3*t], [12., 6.], [0., t]])
            gm.observe(state, np.array([0, 1, 1]), y, np.array([True, False, True]))
            np.testing.assert_array_equal(state['changes'], [0, 0, t-1])
        np.testing.assert_array_equal(state['weights'][2, 3:5], [[0., 1.], [-1., 0.]])
        np.testing.assert_array_equal(state['pos'][1], [2., 0.])
        np.testing.assert_array_equal(w[:, 3:5], np.tile(np.eye(2), (3, 1, 1)))

    def test_periodic_motion_and_lifted_state(self):
        x = np.array([[[31.75, 1.], [.25, 31.5]]])
        w = np.zeros((1, 9, 2))
        w[0, 1:3] = np.eye(2)
        s = gm.initialize(w, x, np.ones((1, 2), bool))
        np.testing.assert_allclose(s['vel'], [[.5, -1.5]])
        gm.observe(s, np.array([0]), np.array([[20., 5.]]), np.array([False]))
        np.testing.assert_allclose(s['pos'], [[.75, 30.]])
        with self.assertRaises(ValueError):
            gm.fit_motion(x, np.ones((1, 2), bool), np.zeros((1, 1), int))

    def test_hidden_change_is_after_a_matched_prefix(self):
        _, commands, before, after, _, _ = training()
        x = env.start(1398600, 4, 70)
        y = env.movie(before, x, commands)
        alternate = env.movie(before, x, commands, after, np.arange(4)+8)
        for i in range(4):
            np.testing.assert_array_equal(y[i, :9+i], alternate[i, :9+i])
            self.assertFalse(np.array_equal(y[i, 9+i:], alternate[i, 9+i:]))

    def test_integer_fixture_and_paired_counts(self):
        path = Path(__file__).with_name('glide-results')/'cpu.json'
        reference = json.loads(path.read_text())
        self.assertEqual(ex.fingerprint(ex.fixture(1399800, 4)), reference['digest'])
        self.assertEqual(reference['comparisons'], 4*(4*32+1)*len(plan.CANDIDATES))
        p, diffs = ex.blank(), []
        for base in (1398601, 1398602):
            r, times = ex.block(base, 2)
            self.assertTrue(all(t >= 0. for t in times.values()))
            self.assertEqual(r['comparisons'], 2*ex.COMPARISONS)
            self.assertEqual(len(r['scores']), len(ex.COLUMNS))
            self.assertEqual(r['totals']['shift']['adaptive']['n'], 2*8)
            self.assertEqual(r['totals']['forecast16']['adaptive']['n'], 2*12)
            self.assertEqual(r['totals']['mechanism']['with_field']['n'], 1)
            self.assertEqual(r['totals']['stable_gap']['adaptive']['n'], 2*len(ex.DROPS))
            z = r['totals']['stable_tight']
            diffs.append((z['adaptive']['correct']-z['greedy']['correct'])/z['adaptive']['n'])
            ex.accumulate(p, json.loads(json.dumps(r)))
        s = ex.summarize(p)
        pair = s['paired']['stable_tight/adaptive-greedy']
        self.assertAlmostEqual(pair['gain'], np.mean(diffs))
        self.assertAlmostEqual(pair['se'], abs(diffs[0]-diffs[1])/2)
        json.dumps(s, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
