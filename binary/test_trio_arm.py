"""Two-link mechanics, unseen perturbations, controls and fixed-cost probes."""
import json
import unittest

import numpy as np

import trio_arm as arm
from batch_experiment import Ranker
from trio_experiment import block, columns, costs


BASE = 5216300


class ArmTests(unittest.TestCase):
    def test_inertia_from_body_jacobians(self):
        """Check inertia independently by summing energies of all moving bodies."""
        for p in (.01, .4, 1.):
            for r in np.linspace(-np.pi, np.pi, 13):
                a, b, d, _, _ = arm.terms(p, r, .1, -.3)
                expected = np.diag([.4**2/3, 0.])
                expected += .65*.3**2/12*np.ones((2, 2))
                for radius, mass in [(.15, .65), (.3, p)]:
                    x, y = -radius*np.sin(r), radius*np.cos(r)
                    jac = np.array([[x, x], [.4+y, y]])
                    expected += mass*jac.T@jac
                self.assertGreater(a*d-b*b, 0.)
                np.testing.assert_allclose([[a, b], [b, d]], expected, atol=1e-14)

    def test_roundtrip_and_free_decay(self):
        params = np.array([[.25, .18, .08], [.65, .22, .13]])
        state = np.array([.2, 1.4, .3, -.6])
        acc = np.array([[.3, .7], [-1., 2.]])
        torque = arm.inverse(state, acc, params)
        nxt = arm.integrate(params, torque[:, None], state)[:, 1]
        np.testing.assert_allclose(nxt[:, 2:], state[2:]+arm.DT*acc)
        np.testing.assert_allclose(nxt[:, :2], state[:2]+arm.DT*nxt[:, 2:])
        end = arm.integrate(params, np.zeros((500, 2)), state)[:, -1]
        self.assertLess(np.max(abs(end[:, 2:])), .02)
        with self.assertRaises(ValueError):
            arm.integrate([-1., .1, .1], torque)

    def test_fit_and_row_independence(self):
        truth = arm.stream(BASE, 2).uniform([.05, .1, .04], [.85, .46, .16], (64, 3))
        clean = arm.integrate(truth, arm.CALIBRATION)
        np.testing.assert_allclose(arm.fit(clean), truth, atol=.006)
        noisy = clean+arm.NOISE*arm.stream(BASE, 3).normal(size=clean.shape)
        estimate = arm.fit(noisy)
        self.assertTrue((abs(truth-estimate).mean(0) < abs(truth-arm.NOMINAL).mean(0)).all())
        np.testing.assert_allclose(arm.fit(noisy[::-1]), estimate[::-1])
        with self.assertRaises(ValueError):
            arm.fit(noisy[:, 1:])

    def test_templates_hold_and_choose(self):
        p = np.array([[.1, .34, .08], [.75, .23, .14]])
        start = np.tile(arm.START, (2, 1))
        target = start[:, :2]+[[.38, -.33], [-.41, .38]]
        for ticks in (16, 32):
            u = arm.templates(p, start, target, ticks)
            self.assertTrue((abs(u) <= arm.LIMIT).all())
            np.testing.assert_array_equal(u[:, :, ::4].repeat(4, axis=2), u)
            pred = arm.integrate(p[:, None], u, start[:, None])[..., -1, :]
            pred = np.rint(pred*[1, 1, .12, .12]*4096)
            goal = np.rint(np.column_stack((target, np.zeros_like(target)))*4096)
            j = np.square(pred-goal[:, None]).sum(2).argmin(1)
            np.testing.assert_array_equal(arm.plan(p, start, target, ticks, Ranker()),
                                          u[np.arange(len(j)), j])

    def test_common_prefix_and_midcourse_reset(self):
        trace = {}
        counts, model = arm.run('039', BASE, 32, Ranker(), lambda: None, trace)
        params = np.asarray(trace['truth'])
        kick = np.asarray(trace['kick'])
        hit = np.any(kick != 0, axis=1)
        self.assertEqual(hit.sum(), 16)
        first = np.asarray(trace['actions']['open'])[:, :16]
        mid = arm.integrate(params, first)[:, -1]
        mid[:, 2:] += kick
        for k, u in trace['actions'].items():
            u = np.asarray(u)
            np.testing.assert_array_equal(first, u[:, :16])
            tail = arm.integrate(params, u[:, 16:], mid)
            np.testing.assert_allclose(tail, np.asarray(trace['paths'][k])[:, 16:])
            score = arm.outcomes(tail[:, -1], np.asarray(trace['target']))['goal']
            self.assertEqual(counts['goal_hit'][k]['correct'], score[hit].sum())
        self.assertEqual(counts['goal_clean']['replan'], counts['goal_clean']['stale'])
        self.assertEqual(model['midpoint'], trace['sensed'][0])

    def test_equal_effort_probe_and_visible_information(self):
        np.testing.assert_allclose(np.square(arm.PROBES).sum(2), .25)
        self.assertTrue((abs(arm.PROBES) <= arm.LIMIT).all())
        trace = {}
        counts, _ = arm.run('040', BASE, 32, Ranker(), lambda: None, trace)
        axis, start = np.asarray(trace['axis']), np.asarray(trace['start'])
        bank = np.asarray(trace['bank'])
        for i in (0, 1):
            self.assertEqual(np.sum((axis == i) & (start[:, 1] == 2.3)), 8)
        uniform = np.asarray(trace['picks']['uniform'])
        picked, _, score = arm.probe_policy(bank, axis, uniform, start)
        alternative, _, _ = arm.probe_policy(bank, 1-axis, uniform, start)
        for name in arm.METHODS:
            np.testing.assert_array_equal(picked[name], trace['picks'][name])
            if name != 'direction':
                np.testing.assert_array_equal(picked[name], alternative[name])
            good = np.array(trace['choices'][name]) == trace['hidden']
            self.assertEqual(counts['identify'][name]['correct'], good.sum())
        expected = score[np.arange(len(axis)), axis].argmax(1)
        np.testing.assert_array_equal(expected, picked['direction'])

    def test_counts_and_export(self):
        for study in arm.STUDIES:
            row = block(study, BASE, 16)
            self.assertEqual(row['comparisons'], 16*costs(study))
            self.assertLess(len(json.dumps(row['model'], allow_nan=False)), 8192)
            for col, size in zip(columns(study), row['sizes']):
                metric = col.split('/')[0]
                expected = 16
                if metric == 'forecast':
                    expected *= 8
                if (metric.endswith(('_hit', '_clean'))
                        or metric in ('shoulder', 'elbow', 'bent', 'right_angle')):
                    expected //= 2
                self.assertEqual(size, expected)


if __name__ == '__main__':
    unittest.main()
