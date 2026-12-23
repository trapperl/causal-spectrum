"""Checks of 059's continuous observations and blind equation discovery."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import free_fit as ff
import free_plan
import living_fit as lf
import pend_discover as plant


BASE = 12046031


class LivingFit(unittest.TestCase):
    def test_quantized_stream_and_current_measurements(self):
        raw = lf.excite(BASE)
        np.testing.assert_array_equal(raw, lf.excite(BASE, lf.STEPS))
        self.assertEqual(raw.shape, (lf.STEPS,))
        self.assertGreater((raw[1:] == raw[:-1]).mean(), .65)
        np.testing.assert_array_equal(lf.command(raw, np.zeros((len(raw), 4))), raw)
        rng = plant.stream(BASE, 6)
        obs = rng.normal(size=(len(raw), 4))*8
        actual = lf.command(raw, obs)
        self.assertTrue(np.isin(actual, free_plan.TORQUES).all())
        self.assertFalse(np.array_equal(actual, raw))
        for j in range(20):
            self.assertEqual(lf.command(raw[j], obs[j]), actual[j])

    def test_alignment_and_partial_sequences(self):
        rng = plant.stream(BASE, 17)
        z = rng.normal(size=(513, 4))
        commands = lf.excite(BASE, 512)
        x, y = lf.pairs(z, commands)
        np.testing.assert_array_equal(x[:, :4], z[:-1])
        np.testing.assert_array_equal(x[:, 4], commands)
        np.testing.assert_allclose(z[0, 2:]+lf.DT*y.cumsum(0), z[1:, 2:], atol=1.e-12)
        with self.assertRaises(ValueError):
            lf.fit(z[:-1], commands)
        with self.assertRaises(ValueError):
            lf.fit(z[:101], commands[:100])
        z[3, 1] = np.nan
        with self.assertRaises(ValueError):
            lf.fit(z, commands)

    def test_backward_updates_match_repeated_fits(self):
        rng = plant.stream(BASE, 4)
        x = rng.normal(size=(256, 12))
        y = 2.1*x[:, 7]+1.3*x[:, 1]+rng.normal(size=len(x))*.04
        use = np.ones(x.shape[1], bool)
        cost = None
        while use.any():
            a = x[:, use]
            gram = a.T@a+1.e-9*np.eye(a.shape[1])
            w = np.linalg.solve(gram, a.T@y)
            if cost is None:
                cost = np.square(y-a@w).sum()/(len(y)-len(w))
            score = w*w/np.linalg.inv(gram).diagonal()
            if min(score) >= 16*cost:
                break
            use[np.where(use)[0][score.argmin()]] = False
        np.testing.assert_array_equal(lf._backward(x, y), use)
        np.testing.assert_array_equal(np.where(use)[0], [1, 7])

    def test_continuous_with_changed_lengths_and_nonzero_start(self):
        rng = plant.stream(BASE, 19)
        count = 6
        params = plant.draw(BASE, count)
        lengths = plant.LENGTHS*(1+rng.uniform(.15, .30, (count, 2))*
                                np.repeat([0., -1., 1.], 2)[:, None])
        path = np.empty((count, lf.STEPS+1, 4))
        path[:, 0] = [np.pi, 0., 0., 0.]
        path[1::2, 0] += [.4, -.5, .2, -.3]
        noise = rng.normal(size=path.shape)*[.0001, .0001, .001, .001]
        commands = np.empty((count, lf.STEPS))
        drive = np.array([lf.excite(BASE+j) for j in range(count)])
        for j in range(lf.STEPS):
            commands[:, j] = lf.command(drive[:, j], path[:, j]+noise[:, j])
            path[:, j+1] = plant.step(params, lengths, path[:, j], commands[:, j])
        np.testing.assert_allclose(path[:, 1:, :2]-path[:, :-1, :2],
                                   lf.DT*path[:, 1:, 2:], atol=1.e-12)
        self.assertLess(abs(path[:, :, 2:]).max(), 25.)
        self.assertLess(abs(path[:, :, 2:].sum(-1)).max(), 25.)
        measured = path+noise
        with patch.object(plant, 'step', side_effect=AssertionError), \
             patch.object(plant, 'expected_law', side_effect=AssertionError), \
             patch.object(ff, '_reference', side_effect=AssertionError):
            early = lf.fit(measured[0, :513], commands[0, :512])
            self.assertIsInstance(early, ff.Law)
            models = [lf.fit(z, u) for z, u in zip(measured, commands)]
        query = rng.uniform(-1., 1., (count, 64, 5))*[np.pi, np.pi, 10., 10., 5.]
        truth = (plant.step(params[:, None], lengths[:, None], query[:, :, :4],
                            query[:, :, 4])[:, :, 2:]-query[:, :, 2:4])/lf.DT
        pred = np.array([model(x) for model, x in zip(models, query)])
        error = np.sqrt(((pred-truth)**2).mean(1)/(truth**2).mean(1)).max(1)
        self.assertGreaterEqual((error < .1).sum(), 4)
        for model, z, u in zip(models, measured, commands):
            report = lf.diagnostics(model, z, u)
            json.dumps(report, allow_nan=False)
            self.assertEqual(report['samples'], lf.STEPS)
            # The planner differentiates its transition with complex steps.
            probes = np.eye(5)*1.e-15j
            delta = free_plan.transition(model, probes).imag*1.e15
            self.assertTrue(np.isfinite(delta).all())
            self.assertGreater(abs(delta[-1, 2:]).max(), .01)


if __name__ == '__main__':
    unittest.main()
