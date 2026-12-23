"""026 evaluation invariants on development seeds only."""
from collections import Counter
import unittest

import numpy as np

import archive_scene as scene
import scientist_model as sm
import scientist_plan as plan


BASE = 2780000


def unit(x):
    return x/np.linalg.norm(x, axis=1, keepdims=True)


class ArchiveSceneTests(unittest.TestCase):
    def test_orders_balance_positions_and_neighbors(self):
        orders = []
        for group in (BASE, BASE+800):
            order = np.stack([scene._order(group+100*j) for j in range(8)])
            for row in [*order, *order.T]:
                self.assertEqual(sorted(row), list(range(8)))
            pairs = {(a, b) for row in order for a, b in zip(row, row[1:])}
            self.assertEqual(len(pairs), 56)
            orders.append(order)
        self.assertFalse(np.array_equal(*orders))

    def test_training_is_sequential_and_well_separated(self):
        for j in range(16):
            n = (16, 32, 256)[j % 3]
            w = scene.worlds(BASE+100*j, n)
            self.assertTrue((w['kind'] == 'train').all())
            np.testing.assert_array_equal(w['family'], np.repeat(list('ABCDEFGH'), n//8))
            directions = w['coefficients']/w['gains'][:, None]
            np.testing.assert_allclose(directions, directions[np.arange(n)//(n//8)*(n//8)])
            z = np.broadcast_to(np.arange(1, 31)/32, (n, 30))
            curves = unit((scene.response(w, z)-z)[::n//8])
            self.assertLess(abs(curves @ curves.T-np.eye(8)).max(), .85)

    def test_panel_counts_and_hidden_states(self):
        for n in (16, 32, 256):
            train = scene.worlds(BASE, n)
            test = scene.worlds(BASE, n, panel=True)
            self.assertEqual(Counter(test['kind']), dict.fromkeys(scene.KINDS, n//4))
            src = dict(zip(train['family'], train['coefficients']/train['gains'][:, None]))
            for name, labels in zip(scene.KINDS, ('ABCD', 'ABCD', 'EFGH', 'X')):
                rows = test['kind'] == name
                families = test['family'][rows]
                self.assertEqual(Counter(families), dict.fromkeys(labels, n//(4*len(labels))))
                u = test['coefficients'][rows]/test['gains'][rows, None]
                if name == 'novel':
                    self.assertTrue((unit(u)[:, 3] > .99).all())
                    continue
                v = np.stack([src[f] for f in families])
                if name == 'changed':
                    angles = np.arccos((unit(u)*unit(v)).sum(axis=1))
                    self.assertTrue(((.12 <= angles) & (angles <= .32)).all())
                    self.assertEqual(len(np.unique(angles)), n//4)
                else:
                    np.testing.assert_allclose(u, v, atol=1e-12)

    def test_fresh_cameras_and_gains_are_replayable(self):
        train = scene.worlds(BASE, 32)
        panel = scene.worlds(BASE, 32, panel=True)
        again = scene.worlds(BASE, 32, panel=True)
        for key in panel:
            np.testing.assert_array_equal(panel[key], again[key])
        self.assertFalse(np.array_equal(panel['kind'], scene.worlds(BASE+1, 32, True)['kind']))
        self.assertEqual(np.unique(np.r_[train['gains'], panel['gains']]).size, 64)
        self.assertEqual(len(np.unique(np.vstack([train['bg'], panel['bg']]), axis=0)), 64)
        actions = np.tile([4, 2, 0, 1], (32, 1))
        movie = scene.record(panel, actions, BASE, 6010)
        self.assertEqual(movie.shape, (32, 5, 32, 32))
        np.testing.assert_array_equal(movie, scene.record(again, actions, BASE, 6010))
        self.assertFalse(np.array_equal(movie, scene.record(panel, actions, BASE, 6011)))
        self.assertEqual(scene.shutter(panel, BASE, 6012).shape, (32, 4, 32, 32))

    def test_grid_matches_all_candidate_trajectories(self):
        for panel in (False, True):
            w = scene.worlds(BASE+7, 16, panel)
            z = np.broadcast_to(sm.GRID, (16, 33))
            curves = scene.response(w, z)
            predicted = np.einsum('ptk,nk->npt', sm.DESIGN, curves)
            commands = np.broadcast_to(plan.ACTIONS, (16, 625, 4))
            np.testing.assert_allclose(scene.motion(w, commands), predicted, atol=1e-12)

    def test_velocity_scale_and_calibration(self):
        z = np.broadcast_to(np.linspace(-1., 1., 1025), (32, 1025))
        for panel in (False, True):
            w = scene.worlds(BASE+29, 32, panel)
            curves = scene.response(w, z)
            np.testing.assert_array_equal(curves[:, ::512], z[:, ::512])
            np.testing.assert_allclose(curves, -curves[:, ::-1], atol=1e-12)
            np.testing.assert_allclose(abs(curves-z).max(axis=1), w['gains'], atol=1e-12)
            self.assertTrue(((w['gains'] >= .31) & (w['gains'] < .49)).all())

    def test_balanced_size_required(self):
        for n in (-16, 0, 8, 24, 255):
            for panel in (False, True):
                with self.assertRaises(ValueError):
                    scene.worlds(BASE, n, panel)


if __name__ == '__main__':
    unittest.main()
