"""Checks for control with a learned acceleration map."""
import unittest
from unittest.mock import patch

from batch_experiment import Ranker
import numpy as np
import pend_discover as plant
import free_plan as m


def oracle(lengths, params):
    def accel(z):
        future = plant.step(params,lengths,z[..., :4],z[..., 4])
        return (future[..., 2:]-z[..., 2:4])/m.DT
    return accel


class DemoFreePlanning(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9200010)

    def test_sparse_solver(self):
        for n in (1, 4, 7, 16, m.T//2-1):
            diag = np.broadcast_to(np.eye(4)*6, (n, 4, 4))
            upper = self.rng.normal(size=(n-1, 4, 4))*.25
            rhs = self.rng.normal(size=(n, 4, 1))
            x = m.solve_blocks(diag, upper, rhs)
            np.testing.assert_allclose(m.dense(diag, upper)@x.ravel(), rhs.ravel(), atol=1.e-12)

    def test_projection_without_simulator(self):
        b = np.array([2., -3.])

        def arbitrary(z):
            return np.sin(z[..., :2])+z[..., 2:4]+b*z[..., 4:]

        z = self.rng.normal(size=(7, 10, 5))
        v = np.concatenate([z[..., :4], arbitrary(z)], axis=-1)
        with patch.object(plant, 'step', side_effect=AssertionError):
            solution = m.inverse(arbitrary, v)
        np.testing.assert_allclose(solution[..., 0], z[..., 4], atol=1.e-12)
        np.testing.assert_allclose(solution[..., 1], 0., atol=1.e-12)

    def test_local_jacobians(self):
        model = oracle(plant.LENGTHS, plant.ctrl.NOMINAL)
        x = m.start(1.)
        dx = self.rng.normal(size=x.shape)
        _, _, g, _, mask = m.hessian(model, x, 4.6, 2.)

        def half_squared(t):
            y = m.residual(model, m.fields(x+t*dx), 4.6)*mask
            return .5*np.sum(y*y)

        h = 1.e-7
        estimate = (half_squared(h)-half_squared(-h))/(2*h)
        np.testing.assert_allclose(g.ravel()@dx.ravel(), estimate, rtol=2.e-6)

    def test_guard_precedes_first_model_query(self):
        def stop():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            m.plan(None, 9200010, stop)

    def test_no_reset_discrete_feedback(self):
        model = oracle(plant.LENGTHS, plant.ctrl.NOMINAL)
        p = m.plan(model, 9200010)
        np.testing.assert_array_equal(p['path'][0], m.DOWN)
        np.testing.assert_array_equal(p['path'][-1], 0.)
        self.assertTrue(p['feasible'])
        self.assertLessEqual(abs(p['torque']).max(), 5.)
        actual = plant.step(plant.ctrl.NOMINAL, plant.LENGTHS, p['path'][:-1], p['torque'])
        self.assertAlmostEqual(abs(actual-p['path'][1:]).max(), p['residual'])
        states = m.DOWN[None].copy()
        bank, rank = m.stack([p]), Ranker()
        for tick in range(m.T+m.HOLD):
            sensed = states+[2*np.pi, -2*np.pi, 0., 0.]
            u = m.choose(bank, sensed, tick, rank)
            self.assertIn(u[0], m.TORQUES)
            states = plant.step(plant.ctrl.NOMINAL, plant.LENGTHS, states, u)
            if tick >= m.T+m.HOLD-50:
                angles = states[0, :2].cumsum()
                self.assertLess(abs(np.angle(np.exp(1j*angles))).max(), .08)


if __name__ == '__main__':
    unittest.main()
