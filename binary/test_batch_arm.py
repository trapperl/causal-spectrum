"""Development-only checks for arm dynamics and the evidence budget."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import batch_arm as arm
from batch_experiment import Ranker, block


BASE = 2837322


class ArmTests(unittest.TestCase):
    def test_gravity_drag_and_inertia(self):
        light = arm.coefficients(.05, .24)
        heavy = arm.coefficients(1.2, .24)
        initial = np.array([.7, -.8])
        trajectory = arm.simulate(light, [1.1], initial)
        inertia = .25*(1/3+.05)
        acceleration = (1.1-.5*9.81*(.5+.05)*np.sin(.7)+.8*.24)/inertia
        speed = -.8+acceleration*arm.DT
        np.testing.assert_allclose(trajectory[1], [.7+speed*arm.DT, speed], atol=1e-12)
        self.assertLess(heavy[0], light[0])
        x = arm.simulate(np.stack([light, heavy]), np.zeros(21), [0., 0.])
        np.testing.assert_array_equal(x, 0.)

    def test_quiet_arm_dissipates_energy(self):
        c = arm.physics(BASE, 16)
        x = arm.simulate(c, np.zeros(300), np.array([.25, .35]))
        energy = x[..., 1]**2/2+c[:, 1, None]*(1-np.cos(x[..., 0]))
        self.assertTrue((energy[:, -1] < energy[:, 0]).all())

    def test_endpoint_and_ranking(self):
        c = arm.physics(BASE, 4)
        x = arm.simulate(c[:, None], arm.ACTIONS, [0., 0.])
        np.testing.assert_allclose(arm._endpoints(c), x[:, :, -1]*[1., .1], atol=1e-12)
        np.testing.assert_allclose(x[:, ::-1], -x, atol=1e-12)
        self.assertEqual(x.shape, (4, 625, 29, 2))
        rank = Ranker()
        target = np.linspace(-.35, .35, 4)
        _, actions, _, _ = arm._execute(c, c, target, rank)
        endpoint = np.rint(4096*arm._endpoints(c))
        cost = ((endpoint[..., 0]-np.rint(4096*target[:, None]))**2 + endpoint[..., 1]**2)
        np.testing.assert_array_equal(actions, arm.ACTIONS[cost.argmin(axis=1)])

    def test_only_sensor_data_enter_fit(self):
        truth = arm.physics(BASE, 24)
        y, u = arm.probe(truth, BASE)
        self.assertFalse(np.array_equal(y, arm.probe(truth, BASE, 1)[0]))
        estimate = arm.fit(y, u)
        np.testing.assert_allclose(estimate[::-1], arm.fit(y[::-1], u[::-1]), atol=1e-10)
        self.assertLess(np.mean(abs(estimate-truth)), .2)
        for k in range(3):
            self.assertLess(np.mean(abs(estimate-truth)[:, k]),
                            np.mean(abs(arm.NOMINAL-truth)[:, k]))
        with self.assertRaises(ValueError):
            arm.fit(y[:, :-1], u)

    def test_no_future_probe_can_change_request_or_unobserved_rows(self):
        # Replace the complete second observation, holding the initial trial fixed.
        before = arm._policies('033', BASE, 64)
        sense = arm._sense
        def disturb(coeff, u, base, part):
            data = sense(coeff, u, base, part)
            if part in (505, 506):
                data[..., 1] += 1.
            return data
        with patch.object(arm, '_sense', disturb):
            after = arm._policies('033', BASE, 64)
        self.assertFalse(np.array_equal(before[2]['always'], after[2]['always']))
        for name, decision in before[3].items():
            np.testing.assert_array_equal(decision, after[3][name])
            np.testing.assert_array_equal(before[2][name][~decision], after[2][name][~decision])
        self.assertTrue(before[3]['adaptive'].any())
        self.assertFalse(before[3]['adaptive'].all())

    def test_archive_and_gate(self):
        bank, truth, kind = arm._library(BASE, 32)
        self.assertEqual(bank.shape, (32, 4, 3))
        self.assertEqual((kind == 'changed').sum(), 16)
        u = np.full((32, 10), 2.625)
        exact = arm.simulate(bank[:, 2], u, np.zeros(2))
        picked, use, best, _ = arm._recall(bank, exact, u)
        self.assertTrue(use.all())
        np.testing.assert_array_equal(best, bank[:, 2])
        np.testing.assert_array_equal(picked, best)
        rejected, use, _, cold = arm._recall(bank, exact+1., u)
        self.assertFalse(use.any())
        np.testing.assert_array_equal(rejected, cold)
        np.testing.assert_array_equal(arm._policies('032', BASE, 32)[0], truth)

    def test_cost_and_trace(self):
        for study in arm.STUDIES:
            t = {}
            record, _ = block(study, BASE, 16, trace=t)
            self.assertEqual(record['comparisons'], 16*3750)
            self.assertEqual(len(t['worlds']), 16)
            self.assertLess(len(json.dumps(record['model'], allow_nan=False)), 32768)
            scores = record['totals']
            for name in arm.ARMS[study]:
                hits = 0
                for w in t['worlds']:
                    p = w['arms'][name]
                    correct = (abs(p['actual'][-1]-w['target']) <= .04
                               and abs(p['actual_speed']) <= .35)
                    self.assertEqual(p['hit'], correct)
                    hits += int(correct)
                    x = arm.simulate(p['coeff'], p['commands'], np.zeros(2))
                    np.testing.assert_allclose(p['predicted'], x[:, 0], atol=1e-11)
                self.assertEqual(hits, scores['goal'][name]['correct'])
                if study == '033':
                    self.assertEqual(scores['utility'][name]['correct'],
                                     5*hits+16-scores['extra'][name]['correct'])
                    self.assertEqual(scores['extra']['random'], scores['extra']['adaptive'])
            for g, arms in scores.items():
                self.assertEqual(len(set(v['n'] for v in arms.values())), 1, g)

    def test_reject_bad_input(self):
        for study, n in [('027', 16), ('028', 15)]:
            with self.assertRaises(ValueError):
                arm.run(study, BASE, n, Ranker(), lambda: None)
        with self.assertRaises(ValueError):
            arm.simulate([1., 2.], [0., 1.], [0., 0.])


if __name__ == '__main__':
    unittest.main()
