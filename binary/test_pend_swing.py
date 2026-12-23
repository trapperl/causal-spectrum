"""Check the reference, discovery interface, timing, baselines and outcomes."""
import unittest

import numpy as np

from batch_experiment import Ranker
import pend_swing as swing
import trio_balance as rig


BASE = 6206620


class SwingTests(unittest.TestCase):
    def test_reference_has_one_motor(self):
        z, u = swing.reference()
        self.assertEqual(z.shape, (swing.T+1, 4))
        np.testing.assert_array_equal(z[0], rig.DOWN)
        np.testing.assert_array_equal(z[-1], np.zeros(4))
        self.assertLess(abs(u).max(), 5.)
        # Check all transitions, including the last step to the upright.
        np.testing.assert_allclose(rig.step(rig.NOMINAL, z[:-1], u), z[1:], atol=2.e-11)
        required, velocity = swing.commands(z[1:-2, :2], rig.NOMINAL)
        np.testing.assert_allclose(required[:, 1], 0., atol=2.e-11)
        np.testing.assert_allclose(required[:, 0], u, atol=2.e-11)
        np.testing.assert_allclose(velocity, z[1:, 2:], atol=2.e-11)

    def test_recover_unknown_transition_from_resets(self):
        rng = np.random.default_rng(BASE)
        z, u = swing.reference()
        matrix = rng.normal(size=(4, 5))
        def observe(d):
            return ((np.column_stack([z, np.r_[u, 0.]])+d) @ matrix.T)[None]
        mid = observe(np.zeros(5))
        samples = [(observe(d), observe(-d)) for d in np.diag(swing.PROBE)]
        a, b, offset = swing.estimate((mid, samples), z)
        jac = np.concatenate([a, b], axis=-1)
        np.testing.assert_allclose(jac, np.broadcast_to(matrix, jac.shape), atol=1.e-10)
        np.testing.assert_allclose(offset[0], mid[0, :-1]-z[1:])

    def test_terminal_policy_and_wrap(self):
        z, u = swing.reference()
        params = swing.draw(np.random.default_rng(BASE), 16)
        data = swing.probe_training(params, z, u)
        a, b, _ = swing.estimate(data, z)
        model_a, model_b = rig.linear(params)
        np.testing.assert_allclose(a[:, -1], model_a, atol=2.e-4)
        np.testing.assert_allclose(b[:, -1], model_b, atol=2.e-7)
        x = np.array([2*np.pi+.01, -2*np.pi+.02, 1., 2.])
        np.testing.assert_allclose(swing.error(x), [.01, .02, 1., 2.])
        self.assertAlmostEqual(swing.tilt(x), .03)
        self.assertEqual(swing.speed(x), 3.)

    def test_matching_queries_do_not_share_information(self):
        z, u = swing.reference()
        params = swing.draw(np.random.default_rng(BASE), swing.LIBRARY)
        data = swing.probe_training(params, z, u)
        bank = rig.calibrate(params, np.zeros((len(params), 81, 4)))
        order = np.array([2, 1, 5, 2])
        rank = Ranker()
        actual = swing.retrieve(data, bank, bank[order], z, u, rank)
        expected = swing.local_policy(data, z, u)
        for trained, selected in zip(expected, actual):
            np.testing.assert_allclose(trained[order], selected)
        self.assertEqual(rank.count, len(order)*len(bank))

    def test_full_trials(self):
        for study in swing.STUDIES:
            rank, trace = Ranker(), {}
            totals, model = swing.run(study, BASE, 16, rank, lambda: None, trace)
            self.assertEqual(rank.count, 16*swing.comparisons(study))
            self.assertEqual(set(totals), set(swing.GROUPS[study]))
            self.assertEqual(model['primary'], swing.METHODS[study][0])
            for name, records in trace['paths'].items():
                z = np.asarray(records)
                u = np.asarray(trace['actions'][name])
                np.testing.assert_array_equal(z[:, 0], np.tile(rig.DOWN, (16, 1)))
                self.assertTrue(np.isin(u, rig.TORQUES).all())
                speed = swing.speed(z)
                angle = swing.tilt(z)
                live = np.logical_and.accumulate(
                    (speed <= swing.SPEED_LIMIT)
                    & ((angle <= rig.FALL) | (np.arange(z.shape[1]) < swing.T)), axis=1)
                self.assertFalse(u[~live[:, :-1]].any())
                # Recompute the entire trajectory without allowing any reset to upright.
                next_state = rig.step(np.asarray(trace['truth'])[:, None], z[:, :-1], u)
                before = swing.KICK_AT-1
                next_state[:, before, 2:] += np.array(trace['kick'])*(
                    speed[:, before] <= swing.SPEED_LIMIT)[:, None]*live[:, before, None]
                next_state[~live[:, :-1]] = z[:, :-1][~live[:, :-1]]
                np.testing.assert_allclose(z[:, 1:], next_state, atol=1.e-11)
                settled = live[:, -1] & (angle[:, -50:].max(1) <= rig.SETTLE)
                for key, mask in [('settle', settled), ('balance', live[:, -1]),
                                  ('capture', live[:, swing.T+20]), ('entry', live[:, swing.T])]:
                    self.assertEqual(totals[key][name], dict(correct=int(mask.sum()), n=16))
            if study == '048':
                self.assertFalse(np.asarray(trace['actions']['passive']).any())
            if study == '050':
                self.assertEqual(np.count_nonzero(np.any(trace['kick'], axis=1)), 8)
                np.testing.assert_array_equal(np.array(trace['paths']['library'])[:, :swing.T+1],
                                              np.array(trace['paths']['no_hold'])[:, :swing.T+1])
                self.assertFalse(np.array(trace['actions']['no_hold'])[:, swing.T:].any())


if __name__ == '__main__':
    unittest.main()
