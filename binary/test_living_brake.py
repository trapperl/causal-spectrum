"""Tests for recovery by commanded torque alone."""
import unittest

import numpy as np

import living_brake as brake
import living_fit as learn
import pend_discover as plant


class Brake(unittest.TestCase):
    def test_quantized_dissipation(self):
        z = np.zeros((401, 4))
        z[:, 2] = np.linspace(-25., 25., len(z))
        u = brake.choose(z, 1)
        np.testing.assert_array_equal(u*4, np.rint(u*4))
        self.assertLessEqual(abs(u).max(), 5.)
        self.assertTrue((u*z[:, 2] <= 0).all())
        self.assertEqual(brake.choose([np.pi, 0., 0., 0.], 0), 0.)
        self.assertEqual(brake.choose([0., 0., 0., 0.], 0), 1.)

    def test_continuous_recovery(self):
        seed, n = 12141000, 48
        rng = np.random.default_rng(seed)
        body = plant.draw(seed, n)
        rods = plant.LENGTHS*(1.+np.tile([0., -1., 1.], n//3)[:, None]*rng.uniform(.15, .30, (n, 2)))

        def sensed(z):
            return z+rng.normal(size=z.shape)*[.002, .002, .02, .02]

        state = np.tile([np.pi, 0., 0., 0.], (n, 1))
        pulses = np.array([learn.excite(seed+i) for i in range(n)])
        for prompt in pulses.T:
            state = plant.step(body, rods, state, learn.command(prompt, sensed(state)))
        # Batch the actual exploration endpoints with previously upright and
        # moving starts. No state gets assigned after this initialization.
        z = np.stack([state, np.zeros_like(state),
                      rng.uniform(-1., 1., state.shape)*[np.pi, np.pi, 8., 8.]])
        for j in range(brake.TICKS):
            z = plant.step(body, rods, z, brake.choose(sensed(z), j))
        tilt = np.angle(np.exp(1j*(z[..., :2].cumsum(-1)-np.pi)))
        self.assertLess(abs(tilt).max(), .03)
        self.assertLess(abs(z[..., 2:].cumsum(-1)).max(), .2)


if __name__ == '__main__':
    unittest.main()
