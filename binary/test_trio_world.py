"""Controls for 041–043, including separating test labels from the online adapter."""
import unittest

import numpy as np

import batch_arm as arm
from batch_experiment import Ranker
import trio_world as world


BASE = 5301200


class WorldTests(unittest.TestCase):
    def test_passive_identity_and_wrong_drag(self):
        q, v = world.RELEASE, 0.
        path = []
        for _ in range(world.FREE_STEPS):
            v -= arm.DT*(20.*q+.8*v)
            q += arm.DT*v
            path.append((q, v))
        coeff = np.array([[3., 20., .8], [3., 20., 2.]])
        errors = world.decay_error(coeff, np.array([path, path]))
        self.assertLess(errors[0], 1e-12)
        self.assertGreater(errors[1], .1)

    def test_thresholds_and_recognition(self):
        feats = dict(brief=np.array([1., 3., 1., 3.]), decay=np.array([1., 1., 3., 3.]))
        answer = np.array([True, False, False, False])
        rules = world.thresholds(feats, answer, ('brief', 'decay'))
        np.testing.assert_array_equal(world.accepts(feats, rules), answer)
        trace = {}
        rank = Ranker()
        totals, model = world.run('041', BASE, 16, rank, lambda: None, trace)
        self.assertEqual(rank.count, 16*world.comparisons('041'))
        self.assertEqual(totals['recognize']['memory'], dict(correct=8, n=16))
        self.assertEqual(totals['harm_changed']['physics']['correct'], 0)
        for k, rule in model['rules'].items():
            np.testing.assert_array_equal(world.accepts(trace['features'], rule), trace['gates'][k])

    def test_learner_switches_and_has_fallback(self):
        y = np.repeat([[0.], [1.], [0.]], 4, axis=1)
        panel = dict(physics=np.zeros_like(y), memory=np.ones_like(y))
        bins = np.array([0, 1, 2])
        x = ({k: np.repeat(v, 20, axis=0) for k, v in panel.items()}, np.repeat(bins, 20), 4)
        policy = world.Router.fit(x, np.repeat(y, 20, axis=0))
        pred, choices = policy.predict((panel, np.array([0, 1, 3]), 4))
        np.testing.assert_array_equal(pred, y)
        np.testing.assert_array_equal(choices, ['physics', 'memory', 'physics'])
        with self.assertRaises(ValueError):
            policy.predict((dict(physics=y), bins, 4))

    def test_standalone_batch_order_and_hidden_fields(self):
        obs, cmd, old, y, shifted, returns = world._cases(BASE, 16, 11220, False, True)
        self.assertEqual([np.count_nonzero(x) for x in (shifted, returns, shifted & returns)],
                         [8, 8, 4])
        panel = world.forecasts(obs, cmd, old)
        self.assertEqual(tuple(panel[0]), ('physics', 'memory'))
        shifted[:] = False
        returns[:] = False
        y[:] = np.nan
        reverse = world.forecasts(obs[::-1], cmd[::-1], old[::-1])
        for name, values in panel[0].items():
            np.testing.assert_allclose(values, reverse[0][name][::-1])
        np.testing.assert_array_equal(panel[1], reverse[1][::-1])
        with self.assertRaises(ValueError):
            world.forecasts(obs, -cmd, old)

    def test_neural_and_non_neural_ablation(self):
        for study in ('042', '043'):
            trace = {}
            rank = Ranker()
            scores, model = world.run(study, BASE, 16, rank, lambda: None, trace)
            self.assertEqual(rank.count, 16*world.comparisons(study))
            self.assertEqual(set(scores), set(world.GROUPS[study]))
            for group, arms in scores.items():
                self.assertEqual(set(arms), set(world.GROUPS[study][group]))
            self.assertEqual(scores['choose']['route']['n'], 16*world.TARGETS)
            self.assertEqual(scores['shift']['route']['n'], 32)
            self.assertGreater(model['recipe']['weights'], 1_000_000)
            p = trace['predictions']
            if study == '043':
                self.assertNotIn('residual', model['routers']['standalone']['experts'])
                self.assertNotIn('memory', model['routers']['no_memory']['experts'])
            for k, picks in trace['picks'].items():
                for name in np.unique(picks):
                    ref = 'raw_residual' if k == 'raw_route' and name == 'residual' else name
                    np.testing.assert_array_equal(p[k][picks == name], p[ref][picks == name])
            for k, pred in p.items():
                expected = (abs(pred-trace['truth']) <= .005).sum()
                self.assertEqual(scores['tight'][k]['correct'], expected)
                costs = np.rint(4096*pred)[None]-np.rint(4096*trace['target'])[:, :, None]
                np.testing.assert_array_equal(trace['choices'][k], abs(costs).argmin(2))


if __name__ == '__main__':
    unittest.main()
