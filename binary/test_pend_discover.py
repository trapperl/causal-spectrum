"""Checks of the hidden plant, observed-data estimators and control scores."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import pend_discover as p


BASE = 6317710


class PendulumDiscovery(unittest.TestCase):
    def setUp(self):
        self.params = p.draw(BASE, 16)
        self.nominal = np.broadcast_to(p.LENGTHS, (16, 2))
        self.rng = p.stream(BASE, 7)

    def test_standard_plant_matches_044(self):
        z = self.rng.uniform(-3., 3., (16, 4))
        u = self.rng.uniform(-5., 5., 16)
        np.testing.assert_allclose(p.step(self.params, self.nominal, z, u),
                                   p.ctrl.step(self.params, z, u), atol=1.e-12)
        jac = p.oracle(self.params, self.nominal)
        np.testing.assert_allclose(jac, np.concatenate(p.ctrl.linear(self.params), axis=2),
                                   atol=1.e-12)
        factors, gain = p.policy(jac)
        for actual, expected in zip(factors, p.ctrl.factors(self.params)):
            np.testing.assert_allclose(actual, expected, rtol=1.e-8, atol=1.e-8)
        self.assertLess(abs(np.linalg.eigvals(jac[:, :, :4]-jac[:, :, 4:]@gain)).max(), 1.)

    def test_changed_geometry(self):
        lengths = self.rng.uniform(.23, .53, (16, 2))
        jac = p.oracle(self.params, lengths)
        for k, x in enumerate(np.eye(5)*1.e-6):
            measured = p.step(self.params, lengths, x[:4], x[4])
            np.testing.assert_allclose(measured*1.e6, jac[:, :, k], atol=1.e-8)
        z = self.rng.normal(size=(16, 4))
        no_gravity = p.step(self.params, lengths, z, 0., 0.)
        doubled = p.step(self.params, lengths, z, 0., 2*9.81)
        np.testing.assert_allclose(p.step(self.params, lengths, z, 0.),
                                   .5*(no_gravity+doubled), atol=1.e-12)

    def test_expected_coefficients_and_holdouts(self):
        coeff, den = p.expected_law(self.params)
        tr = p._samples(self.params, self.rng, 64, 'train')[0]
        z = p._samples(self.params, self.rng, 64, 'folded')
        self.assertTrue((abs(tr[..., 4]) <= 3.).all())
        self.assertTrue((abs(z[..., 4]) >= 3.25).all())
        self.assertTrue((abs(z[..., 1]) >= 2.45).all())
        for panel in (z, tr):
            x, h = p.dictionary(panel)
            self.assertEqual(x.shape[-1], len(p.TERMS))
            self.assertEqual(p.polynomial(panel).shape[-1], 40)
            pred = p._predict(x, h, coeff, den)
            np.testing.assert_allclose(pred, p.acceleration(self.params, panel), atol=1.e-10)
        self.assertEqual(len(p.TERMS), len(set(p.TERMS)))

    def test_learners_have_no_plant_access(self):
        training, held = [p._samples(self.params, self.rng, m, 'train') for m in (128, 32)]
        obs, u = p.probes(self.params, self.nominal, self.rng, 24)
        with patch.object(p, 'expected_law', side_effect=AssertionError), \
             patch.object(p, 'step', side_effect=AssertionError), \
             patch.object(p, 'oracle', side_effect=AssertionError):
            fits = p.discover(training, held, Ranker())[0]
            self.assertEqual(set(fits), set(p.WORLD[:4]))
            model = p.fit_transition(obs, u)
            self.assertEqual(model.shape, (16, 4, 5))
            np.testing.assert_allclose(model[::-1], p.fit_transition(obs[::-1], u[::-1]))
            p.policy(model)
        with self.assertRaises(ValueError):
            p.fit_transition(obs[:, :, :-1], u)

    def test_linear_recovery_without_mechanical_structure(self):
        # Arbitrary transition matrices including deliberately non-kinematic rows.
        truth = np.eye(4, 5)+self.rng.normal(0., .12, (16, 4, 5))
        state = self.rng.normal(size=(16, 30, 4))
        u = self.rng.normal(size=(16, 30, 4))
        path = [state]
        for j in range(4):
            x = np.concatenate([state, u[:, :, j:j+1]], axis=2)
            state = x@truth.swapaxes(1, 2)
            path.append(state)
        observed = np.stack(path, axis=2)
        fit = p.fit_transition(observed, u)
        np.testing.assert_allclose(fit, truth, atol=1.e-8)
        np.testing.assert_allclose(p.fit_transition(observed, u, fit), truth, atol=1.e-8)
        self.assertGreater(abs(p.kinematics(fit)-truth).max(), .1)

    def test_all_studies_and_trials(self):
        for study in p.STUDIES:
            rank, trace = Ranker(), {}
            totals, model = p.run(study, BASE, 16, rank, lambda: None, trace)
            self.assertEqual(totals.keys(), p.GROUPS[study].keys())
            for metric, scores in totals.items():
                self.assertEqual(tuple(scores), p.GROUPS[study][metric])
                count = 8 if metric in ('clean', 'recovery', 'longer', 'shorter') else 16
                self.assertEqual({s['n'] for s in scores.values()}, {count})
            self.assertEqual(rank.count, 16*p.comparisons(study))
            self.assertLess(len(json.dumps(model, allow_nan=False)), 32768)
            if study == '051':
                self.assertEqual(trace['law'][0], model['law'])
                self.assertTrue(all(x['oracle']['correct'] == 16 for x in totals.values()
                                    if 'oracle' in x))
                continue
            self.assertEqual(trace['fit'][0], model['transition'])
            for name, paths in trace['paths'].items():
                z = np.array(paths)
                q = abs(z[:, :, :2].cumsum(axis=2)).max(2)
                keep = q <= .35
                live = keep.all(axis=1)
                settled = live & (q[:, -50:] <= .08).all(axis=1)
                np.testing.assert_array_equal(settled, trace['settled'][name])
                self.assertEqual(totals['settle'][name]['correct'], settled.sum())
                self.assertEqual(totals['balance'][name]['correct'], live.sum())
                commands = np.array(trace['actions'][name])
                self.assertTrue(np.isin(commands, p.ctrl.TORQUES).all())
                np.testing.assert_array_equal(commands[~keep[:, :-1]], 0.)
                nxt = p.step(np.array(trace['truth'])[:, None], np.array(trace['lengths'])[:, None],
                             z[:, :-1], commands)
                nxt[:, 99, 2:] += np.array(trace['kick'])*keep[:, 100:101]
                np.testing.assert_allclose(np.where(keep[:, :-1, None], nxt, z[:, :-1]), z[:, 1:])


if __name__ == '__main__':
    unittest.main()
