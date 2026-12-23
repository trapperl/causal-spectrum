"""019 and 020 checks using development worlds only."""
import json
from unittest import TestCase, mock

import numpy as np

import inquiry_flight as q
from glide_experiment import discover
from patrol_model import Fleet


class InquiryTests(TestCase):
    def test_benefit_fit_and_bad_targets(self):
        x = np.zeros((16, 8))
        x[:, 0] = 1.
        x[8:, 1] = 1.
        gain = np.where(x[:, 1] == 1., 2., -2.)
        policy = q.fit_policy(x, gain)
        self.assertEqual(policy['samples'], 16)
        self.assertEqual(policy['frequency'], .5)
        np.testing.assert_array_equal(x @ policy['weights'] > 0, gain > 0)
        with self.assertRaises(ValueError):
            q.fit_policy(x, gain[:-1])
        x[0, 2] = np.nan
        with self.assertRaises(ValueError):
            q.fit_policy(x, gain)

    def test_count_all_sixteen_future_costs_only(self):
        near = np.zeros((2, 2, 128), bool)
        near[1, 0, 5:23] = True
        near[0, 1, 4:16] = True
        contexts = np.ones((2, 8))
        with mock.patch.object(q, 'fit_policy') as fitter:
            q._targets(near, [(5, np.array([0, 1]), contexts)])
        x, y = fitter.call_args.args
        np.testing.assert_array_equal(x, contexts)
        np.testing.assert_array_equal(y, [16, -10])

    def test_world_and_cost_contract(self):
        for study, cost in [('019', 320000), ('020', 480000)]:
            w = q._world(study, 2097020, 8)
            self.assertEqual(q.comparisons(study), cost)
            self.assertEqual(w['stable'].sum(), 2)
            self.assertEqual(w['event'].sum(), 30)
            self.assertEqual(w['regimes'].max(), 5 if study == '020' else 2)
            for metric, pairs in q.contrasts(study).items():
                for a, b in pairs:
                    self.assertIn(a, q.groups(study)[metric])
                    self.assertIn(b, q.groups(study)[metric])
        with self.assertRaises(ValueError):
            q.run('019', 2097020, 4)

    def test_matching_and_live_decision_inputs(self):
        base = 2097030
        w = q._world('019', base, 8)
        model = discover(base, w['old'], w['bg'], {}, lambda: None)
        actor = q.Inquiry(model['detector'], model['weights'], w['warm'],
                          ['learned', 'random', 'hybrid', 'memory']*2)
        actor.set_goal(w['goal_images'][:, :1])
        a = np.arange(8) % 5
        info = dict(predicted=actor.state['pos'].copy(), alarm=np.ones(8, bool))
        positive = dict(weights=[1.] + [0.]*7, frequency=.5)
        draw = np.arange(8) / 8.
        actor._begin(info['alarm'])
        actor.decide(info, a, positive, draw)
        np.testing.assert_array_equal(actor.choose()[1], [1, 1, 0, 1, 1, 0, 0, 1])
        # Changing value estimates cannot interrupt a decision between alarms.
        info['alarm'][:] = False
        actor.decide(info, a, dict(weights=[-1.]*8, frequency=0.), draw)
        np.testing.assert_array_equal(actor.choose()[1], [1, 1, 0, 1, 1, 0, 0, 1])
        # Twins fork with matching state, trajectory and memory even if the
        # alternative branch arrived at different estimates on its prior trial.
        p, v = w['start']
        actor.bank._next[4] = 2
        actor.age[4] = 9
        q._fork(actor, np.array([0]), p, v)
        self.assertEqual(actor.age[4], 0)
        self.assertEqual(actor.bank.export(0), actor.bank.export(4))
        for array in (p, v, *actor.state.values()):
            np.testing.assert_array_equal(array[0], array[4])

    def test_baseline_actions_and_exact_planning_flags(self):
        base = 2097040
        w = q._world('019', base, 8)
        model = discover(base, w['old'], w['bg'], {}, lambda: None)
        args = model['detector'], model['weights'], w['warm'], ['passive', 'memory']*4
        ours, reference = q.Inquiry(*args), Fleet(*args)
        for f in (ours, reference):
            f.set_goal(w['goal_images'][:, :1])
            f._begin(np.ones(8, bool))
        for _ in range(8):
            action, probe = ours.choose()
            ref_action, ref_probe = reference.choose()
            np.testing.assert_array_equal(action, ref_action)
            np.testing.assert_array_equal(probe, ref_probe)
            for f in (ours, reference):
                f.observe(action, f.state['pos'].copy(), np.ones(8, bool), np.zeros(8, bool))
        marker = object()
        with mock.patch.object(q.plan, 'select', return_value=np.zeros(8, int)) as fn:
            ours.choose(marker, True)
        self.assertEqual(fn.call_args.args[-2:], (marker, True))

    def test_training_is_separate_and_export_has_no_labels(self):
        base = 2097050
        trace = {}
        with mock.patch.object(q.scene, 'world', wraps=q.scene.world) as worlds:
            totals, model, times, count = q.run('020', base, 8, trace=trace)
        self.assertEqual([c.args[1] for c in worlds.call_args_list],
                         [base+10000, base+10001, base, base+1])
        self.assertEqual(count, q.comparisons('020')*8)
        self.assertEqual(set(times), {'fit', 'planning', 'other'})
        self.assertEqual(set(totals), set(q.groups('020')))
        self.assertEqual(len(trace['rows']), 128)
        self.assertTrue(all(not row['probe'][1] for row in trace['rows']))
        for name, values in totals.items():
            self.assertEqual(len({v['n'] for v in values.values()}), 1, name)
        self.assertEqual(totals['changed']['hybrid']['n'], 6*128)
        self.assertEqual(totals['rapid']['learned']['n'], 3*128)
        self.assertEqual(totals['recurring']['learned']['n'], 3*128)
        self.assertEqual(set(model), {'format', 'strategy', 'pilot', 'policy'})
        self.assertEqual(set(model['policy']), {'weights', 'samples', 'frequency'})
        self.assertGreater(model['policy']['samples'], 0)
        model = json.loads(json.dumps(model, allow_nan=False))
        world = q._world('020', base, 8)
        i = trace['index']
        args = world['warm'][i], world['goal_images'][i, 0]
        for strategy in ('learned', 'hybrid'):
            model['strategy'] = strategy
            if strategy == 'hybrid':
                del model['policy']
            pilot = q.Pilot(model, *args)
            self.assertEqual(pilot.export(), model)
            command, probing = pilot.choose()
            self.assertIn(command, range(5))
            self.assertFalse(probing)
            feedback = pilot.update(command, args[0][1])
            self.assertIn('alarm', feedback)


if __name__ == '__main__':
    import unittest
    unittest.main()
