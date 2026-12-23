"""025 simulator invariants on development blocks only."""
import unittest

import numpy as np

import cumulative_scene as scene


BASE = 2680000


def residuals(w):
    z = np.broadcast_to(np.arange(33)/32., (len(w['kind']), 33))
    return scene.response(w, z)-z


class SceneTests(unittest.TestCase):
    def test_pure_phases_and_return(self):
        for n in (16, 32, 256):
            w = scene.worlds(BASE, n)
            phases = np.repeat(np.arange(8), n//8)
            np.testing.assert_array_equal(w['phase'], phases)
            expected = np.array(['A', 'B', 'C', 'D', 'D2', 'E', 'F', 'A'])
            np.testing.assert_array_equal(w['kind'], expected[phases])
            np.testing.assert_array_equal(w['gains'][:, 1], 0.)
            curves = residuals(w)/w['gains'][:, :1]
            for row in range(n):
                first = np.flatnonzero(w['kind'] == w['kind'][row])[0]
                np.testing.assert_allclose(curves[row], curves[first], atol=1e-12)

    def test_panel_is_fixed_but_independently_drawn(self):
        train = scene.worlds(BASE, 32)
        panel = scene.worlds(BASE, 32, panel=True)
        self.assertEqual(list(panel['kind']), list('AAAABBBBCCCCDDDD')
                         + 'AB AB AC AC AD AD BC BC BD BD CD CD G G G G'.split())
        self.assertFalse((train['bg'] == panel['bg']).all(axis=(1, 2)).any())
        self.assertTrue((train['gains'][:, 0] != panel['gains'][:, 0]).all())
        shapes = dict(zip(train['kind'], residuals(train)/train['gains'][:, :1]))
        self.assertNotIn('G', shapes)
        for name, gains, curve in zip(panel['kind'][:28], panel['gains'], residuals(panel)):
            factor = .7 if len(name) == 2 else 1.
            self.assertTrue(np.all((gains[:len(name)] >= .31*factor)
                                   & (gains[:len(name)] <= .49*factor)))
            expected = sum(g*shapes[key] for g, key in zip(gains, name))
            np.testing.assert_allclose(curve, expected, atol=1e-12)

    def test_drift_is_the_only_near_duplicate(self):
        previous = None
        for base in (BASE, BASE+3, BASE+51, BASE+99):
            train = residuals(scene.worlds(base, 16))
            held_out = residuals(scene.worlds(base, 32, panel=True))[-1]
            curves = np.vstack((train[:14:2], held_out))[:, 1:31]
            unit = curves/np.linalg.norm(curves, axis=1, keepdims=True)
            similarity = abs(unit @ unit.T)
            self.assertTrue(.94 < similarity[3, 4] < .99)
            similarity[3, 4] = similarity[4, 3] = 0.
            np.fill_diagonal(similarity, 0.)
            self.assertLess(similarity.max(), .90)
            if previous is not None:
                self.assertTrue((np.linalg.norm(unit-previous, axis=1) > 1e-6).all())
            previous = unit

    def test_odd_anchored_and_bounded(self):
        z = np.broadcast_to(np.linspace(-1., 1., 1025), (32, 1025))
        for panel in (False, True):
            w = scene.worlds(BASE, 32, panel=panel)
            v = scene.response(w, z)
            np.testing.assert_array_equal(v[:, ::512], z[:, ::512])
            np.testing.assert_allclose(v, -v[:, ::-1], atol=1e-12)
            self.assertLess(abs(v).max(), 2.5)
            singles = w['gains'][:, 1] == 0.
            peak = abs(v-z).max(axis=1)[singles]
            self.assertTrue(((.3 < peak) & (peak < .5)).all())

    def test_flexible_trajectories_reset_and_integrate(self):
        w = scene.worlds(BASE, 16)
        actions = np.tile([4, 2, 0, 3, 1, 4], (16, 1))
        signal = np.tile([.5, .25, -.375, .0625, -.21875, .390625], (16, 1))
        path = np.cumsum(scene.response(w, signal), axis=-1)
        batch = np.stack((actions, 4-actions), axis=1)
        np.testing.assert_allclose(scene.motion(w, batch), np.stack((path, -path), axis=1))
        np.testing.assert_allclose(scene.motion(w, actions[:, :1]), path[:, :1])

    def test_paired_cameras(self):
        w = scene.worlds(BASE, 16)
        actions = np.full((16, 6), 4)
        right = scene.record(w, actions, BASE, 5011)
        left = scene.record(w, 4-actions, BASE, 5011)
        self.assertEqual(right.shape, (16, 7, 32, 32))
        np.testing.assert_array_equal(right[:, 0], left[:, 0])
        self.assertFalse(np.array_equal(right[:, 1:], left[:, 1:]))
        self.assertFalse(np.array_equal(right[:, 0], scene.record(w, actions, BASE, 5012)[:, 0]))
        blank = scene.shutter(w, BASE, 5013)
        self.assertEqual(blank.shape, (16, 4, 32, 32))
        np.testing.assert_array_equal(blank, scene.shutter(w, BASE, 5013))

    def test_reject_invalid_batches(self):
        for n, panel in ((8, False), (31, False), (16, True)):
            with self.assertRaises(ValueError):
                scene.worlds(BASE, n, panel=panel)
        w = scene.worlds(BASE, 16)
        for a in [np.zeros((16, 0), int), np.ones((16, 4)), np.full((16, 4), -1),
                  np.full((16, 4), 5), np.ones((12, 4), int)]:
            with self.assertRaises(ValueError):
                scene.motion(w, a)


if __name__ == '__main__':
    unittest.main()
