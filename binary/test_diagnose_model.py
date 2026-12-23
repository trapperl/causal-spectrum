"""Mechanism, information gain, leakage and integration checks for 013."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import diagnose_experiment as ex
import diagnose_model as dm
import diagnose_scene as scene
import diagnose_verify as check
import diagnose_vision as optics
import glide_model as gm
import glide_scene as env


class MathTests(unittest.TestCase):
    def test_compare_data_space_and_parameter_space_evidence(self):
        rng = env.stream(1497600, 1)
        x = rng.normal(size=(4, 12, 7))+1j*rng.normal(size=(4, 12, 7))
        y = rng.normal(size=(4, 12))+1j*rng.normal(size=(4, 12))
        sigma = np.array([.08, .035, .07, .05])
        fit = dm.hypotheses(np.zeros((4, 9, 2)), x, y, sigma)
        for i in range(4):
            for j, selected in enumerate(dm.ENABLE):
                scale = selected*dm.SCALES
                z = x[i]*scale
                kernel = z @ z.conj().T / sigma[i]**2
                cov = np.eye(len(z))+kernel
                adjusted = np.linalg.solve(cov, y[i])
                delta = scale*z.conj().T.dot(adjusted)/sigma[i]**2
                score = (np.linalg.slogdet(cov)[1]
                         + np.vdot(y[i], adjusted-y[i]).real/sigma[i]**2)
                self.assertAlmostEqual(fit['scores'][i, j], score, places=5)
                np.testing.assert_allclose(fit['deltas'][i, j], delta, atol=1e-8)

    def test_information_first_action_against_direct_two_step_determinant(self):
        rng = env.stream(1497600, 2)
        n = 5
        w = rng.normal(scale=.2, size=(n, 9, 2))
        x = rng.normal(size=(n, 6, 7))+1j*rng.normal(size=(n, 6, 7))
        fit = dm.hypotheses(w, x, np.zeros((n, 6)), np.full(n, .08))
        pos, vel = env.start(1497600, n, 3)
        score = np.empty((n, 5, 5))
        for a in range(5):
            first = np.full(n, a)
            p, v = gm.move(w, pos, vel, first)
            z = dm._features(pos, vel, first)
            for b in range(5):
                design = np.stack((z, dm._features(p, v, np.full(n, b))), 1)*dm.SCALES
                cov = design @ fit['covariance'] @ design.conj().swapaxes(1, 2)
                score[:, a, b] = np.linalg.slogdet(np.eye(2)+cov)[1]
        choice = dm._information(fit, pos, vel)
        np.testing.assert_allclose(score[np.arange(n), choice].max(1), score.max((1, 2)))

    def test_each_subset_and_no_unselected_edits(self):
        rng = env.stream(1497600, 4)
        old = rng.normal(size=(16, 9, 2))
        z = rng.normal(size=(16, 16, 7))+1j*rng.normal(size=(16, 16, 7))
        coeff = dm.ENABLE*dm.SCALES*(1-.3j)
        y = (z*coeff[:, None]).sum(2)
        result = dm.hypotheses(old, z, y, np.full(16, .035))
        np.testing.assert_array_equal(result['axes'], dm.MASKS)
        columns = ([], [1, 2], [3], [4], [5, 6, 7, 8])
        for w, updated, row in zip(old, result['weights'], dm.MASKS):
            for active, cols in zip([False, row[2], row[0], row[1], row[3]], columns):
                if not active:
                    np.testing.assert_array_equal(w[cols], updated[cols])
            np.testing.assert_array_equal(w[0], updated[0])

    def test_camera_vs_backdrop_across_wrap(self):
        registered = np.array([[30., 31.], [30., 31.]])
        pose = np.array([[0, 5, 0], [0, 5, 0]])
        expected = np.array([[30., 31.], [3., 31.]])
        np.testing.assert_array_equal(dm.resolve_translation(registered, pose, expected+.1), expected)
        with self.assertRaises(ValueError):
            dm.resolve_translation(registered, pose+1, expected)

    def test_factorial_and_isolated_reversals(self):
        for n in (32, 64):
            w = scene.world(1497600, n)
            labels = w['labels']
            np.testing.assert_array_equal(np.bincount(labels @ (1 << np.arange(5))), np.full(32, n//32))
            self.assertEqual(w['reversal'].sum(), n//4)
            self.assertTrue((w['reversal'] & (labels.sum(1) == 1)).any())
            old, new = w['old']['motor'], w['new']['motor']
            np.testing.assert_array_equal((old != new).any(2), w['axes'])
            np.testing.assert_array_equal((old == -new).all(2).any(1), w['reversal'])
        with self.assertRaises(ValueError):
            scene.world(1497600, 17)

    def test_cuda_costs(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        self.assertEqual(ex.fixture(1497600, 32), ex.fixture(1497600, 32, torch, True))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.n = 1497700, 32
        cls.tape = {}
        cls.result, cls.times = ex.block(cls.base, cls.n, trace=cls.tape)

    def test_complete_trial(self):
        sizes = check.denominators(self.result)
        self.assertEqual(len(sizes), len(set(ex.COLUMNS)))
        self.assertEqual(self.result['comparisons'], self.n*ex.COMPARISONS)
        self.assertEqual(sizes[ex.COLUMNS.index('solo_flip8/active')], 8)
        self.assertEqual(sizes[ex.COLUMNS.index('mixed/active')], 26)
        self.assertEqual(sizes[ex.COLUMNS.index('goal/active')], self.n*8)
        for policy in ex.PROBES:
            self.assertEqual(len(self.tape['probes'][policy]), 16)
            for step in self.tape['probes'][policy]:
                self.assertNotEqual(step['guess'], step['runner'])
                self.assertGreaterEqual(step['margin'], 0.)
        self.assertEqual(len(json.dumps(self.result['model'])) < 65536, True)

    def test_saved_pilot_matches_every_command(self):
        world = scene.world(self.base, self.n)
        state, _, frames, goal = ex.start_flight(self.base, world)
        saved = json.loads(json.dumps(self.result['model'], allow_nan=False))
        controller = dm.Pilot(dm.load(saved), frames[0], goal[0, 0])
        for t, step in enumerate(self.tape['runs']['active']):
            with patch.object(env, 'step', side_effect=AssertionError):
                a = controller.choose()
            self.assertEqual(a, step['command'])
            state = env.step(world['new'], *state, np.full(self.n, a))
            image = optics.render(world['bg'], state[0][:, None], env.stream(self.base, 860+t),
                                  world['pose'], world['style'])
            controller.update(a, image[0, 0])
            np.testing.assert_allclose(controller.state['pos'][0], step['estimate'], atol=1e-7)
        for bad in [dict(seed=self.base), dict(pose=[0, -1, 0]), dict(appearance=0),
                    dict(weights=np.full((9, 2), np.nan))]:
            with self.assertRaises(ValueError):
                dm.load(dict(saved, **bad))

    def test_single_world_reproduces_probes_without_labels(self):
        world = scene.world(self.base, self.n)
        model = ex.discover(self.base, world['old'], world['bg'], {}, lambda: None)
        start, commands, _, film = scene.watch(self.base, world)
        one = gm.load(gm.export(model))
        with patch.object(scene, 'world', side_effect=AssertionError):
            cal = dm.monitor(one, film[:1], commands[:1])
            agent = dm.Investigator(one, cal, film[:1, -2:])
        for i, step in enumerate(self.tape['probes']['active']):
            a = agent.choose()
            self.assertEqual(a.tolist(), [step['command']])
            start = env.step(world['new'], *start, np.full(self.n, a[0]))
            image = optics.render(world['bg'], start[0][:, None], env.stream(self.base, 810+i),
                                  world['pose'], world['style'])
            agent.update(a, image[:1])
            self.assertEqual(agent.guess()[0].tolist(), step['guess'])
        with self.assertRaises(ValueError):
            agent.choose()
        with self.assertRaises(ValueError):
            agent.update(a, image[:1])
        check.model_difference(self.result['model'], dm.export(agent.repaired()))


if __name__ == '__main__':
    unittest.main()
