"""Independent checks of gravity, actuation, local planning and sustained balance."""
import unittest

import numpy as np

from batch_experiment import Ranker
from trio_experiment import block, columns, costs
import trio_balance as balance


BASE = 5424760
PARAMS = np.array([[.05, .25, .10], [.35, .24, .06], [.65, .22, .10], [.85, .12, .15]])


class BalanceTests(unittest.TestCase):
    def test_gravity_from_height_and_passive_elbow(self):
        rng = balance.stream(BASE, 7)
        z = rng.uniform(-.5, .5, (4, 4))
        p, f, g = PARAMS.T

        def potential(q, r):
            shoulder = .4*np.cos(q)
            elbow = .3*np.cos(q+r)
            return 9.81*(shoulder/2+.65*(shoulder+elbow/2)+p*(shoulder+elbow))

        q, r, v, w = z.T
        h = 1e-6
        x, y = balance.gravity(p, q, r)
        np.testing.assert_allclose(x, (potential(q-h, r)-potential(q+h, r))/(2*h), atol=1e-8)
        np.testing.assert_allclose(y, (potential(q, r-h)-potential(q, r+h))/(2*h), atol=1e-8)
        u = np.array([1., -1., 0., 2.])
        nxt = balance.step(PARAMS, z, u)
        accel = (nxt[:, 2:]-z[:, 2:])/balance.DT
        required = balance.inverse(z, accel, PARAMS)-np.stack((x, y), axis=1)
        np.testing.assert_allclose(required, np.column_stack((u, np.zeros_like(u))), atol=1e-12)
        np.testing.assert_array_equal(balance.step(PARAMS, np.zeros_like(z), 0.), np.zeros_like(z))

    def test_linearization_and_local_stability(self):
        a, b, p = balance.value(PARAMS)
        linear = np.concatenate((a, b), axis=-1)
        for j, probe in enumerate(np.eye(5)*1e-6):
            obs = balance.step(PARAMS, probe[:4], probe[4])
            np.testing.assert_allclose(obs*1e6, linear[:, :, j], atol=1e-9)
        self.assertTrue((np.linalg.eigvalsh(p) > 0).all())
        bt = b.swapaxes(1, 2)
        k = (bt@p@a)/(balance.PRICE+bt@p@b)
        self.assertTrue((abs(np.linalg.eigvals(a)).max(1) > 1.).all())
        self.assertTrue((abs(np.linalg.eigvals(a-b@k)).max(1) < 1.).all())

    def test_quantized_bellman_cost(self):
        states = balance.stream(BASE, 10).normal(size=(4, 4))*.02
        a, b, p = balance.value(PARAMS)
        u = balance.TORQUES[None, :, None]
        future = (a@states[..., None]).swapaxes(1, 2)+b.swapaxes(1, 2)*u
        direct = np.einsum('nki,nij,nkj->nk', future, p, future)+balance.PRICE*u[..., 0]**2
        rank = Ranker()
        chosen = balance.choose(balance.factors(PARAMS), states, rank)
        # Fixed states keep the unquantized minimizers away from ties.
        np.testing.assert_array_equal(chosen, balance.TORQUES[direct.argmin(1)])
        self.assertEqual(rank.count, 4*len(balance.TORQUES))

    def test_only_hanging_trial_enters_fit(self):
        clean = balance.calibrate(PARAMS, 0.)
        np.testing.assert_allclose(balance.fit(clean), PARAMS, atol=.01)
        prior, truth, readings, changed, _, _, _ = balance.scenarios(BASE, 64)
        est = balance.fit(readings)
        self.assertLess(abs(est-prior).mean(), .03)
        np.testing.assert_allclose(abs(truth[:, 0]-prior[:, 0]), changed*.25, atol=1e-12)
        np.testing.assert_array_equal(truth[:, 1:], prior[:, 1:])
        np.testing.assert_allclose(est[::-1], balance.fit(readings[::-1]))
        with self.assertRaises(ValueError):
            balance.fit(readings[:, :-1])

    def test_replay_and_post_kick_denominators(self):
        tr = {}
        row = block('044', BASE, 16, trace=tr)
        self.assertEqual(row['comparisons'], 16*costs('044'))
        scores = dict(zip(columns('044'), row['scores']))
        sizes = dict(zip(columns('044'), row['sizes']))
        kick = np.array(tr['kick'])
        kicked = np.any(kick != 0., axis=1)
        changed = np.array(tr['changed'])
        self.assertEqual(kicked.sum(), 8)
        self.assertEqual(changed.sum(), 8)
        self.assertEqual((kicked & changed).sum(), 4)
        self.assertEqual(scores['balance/passive'], 0)
        for name in balance.POLICIES:
            states = np.array(tr['paths'][name])
            commands = np.array(tr['actions'][name])
            self.assertTrue(np.isin(commands, balance.TORQUES).all())
            if name == 'passive':
                np.testing.assert_array_equal(commands, 0.)
            # Re-execute in parallel using the live state and verify each stored transition.
            prev = states[:, :-1]
            live = balance.tilt(prev) <= balance.FALL
            nxt = balance.step(np.asarray(tr['truth'])[:, None], prev, commands)
            nxt[:, balance.KICK_AT-1, 2:] += kick*(balance.tilt(nxt[:, balance.KICK_AT-1])
                                                  <= balance.FALL)[:, None]
            np.testing.assert_allclose(np.where(live[..., None], nxt, prev), states[:, 1:])
            np.testing.assert_array_equal(commands[~live], 0.)
            angles = states[:, :, :2].cumsum(-1)
            held = abs(angles).max((1, 2)) <= .35
            settled = held & (abs(angles[:, -50:]).max((1, 2)) <= .08)
            np.testing.assert_array_equal(held, tr['balanced'][name])
            np.testing.assert_array_equal(settled, tr['settled'][name])
            self.assertEqual(scores['settle/'+name], settled.sum())
            self.assertEqual(scores['recovery/'+name], settled[kicked].sum())
            self.assertEqual(scores['same_kick/'+name], settled[kicked & ~changed].sum())
            self.assertEqual(sizes['recovery/'+name], 8)
            self.assertEqual(sizes['same_kick/'+name], 4)


if __name__ == '__main__':
    unittest.main()
