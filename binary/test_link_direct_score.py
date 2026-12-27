"""Tests for the integer response-score planner, without the physics adapter."""
import ast
import inspect
import unittest

import numpy as np

import link_direct_score as score


class Scores(unittest.TestCase):
    def test_integer_only(self):
        for node in ast.walk(ast.parse(inspect.getsource(score))):
            self.assertNotIsInstance(node, ast.Div)
            if isinstance(node, ast.Constant):
                self.assertNotIsInstance(node.value, (float, complex))

    def test_panel_and_instrument_contract(self):
        words = np.zeros(128, dtype=np.int64)
        path = np.full((129, 4), 29, dtype=np.int64)
        x, u = score.panel(words, path)
        self.assertEqual(x.shape, (129, 81, 1, 4))
        self.assertEqual(u.size * len(x) * x.shape[1], 428409)
        np.testing.assert_array_equal(u.ravel(), np.arange(-20, 21))
        np.testing.assert_array_equal(x[0]-29, x[-1])
        self.assertEqual(len(np.unique(x[0, :, 0], axis=0)), 81)
        with self.assertRaises(ValueError):
            score.Score(words, path, np.zeros((129, 81, 41, 4)))
        with self.assertRaises(ValueError):
            score.Score(words, path, np.zeros((129, 81, 40, 4), dtype=np.int64))
        words[30] = 21
        with self.assertRaises(ValueError):
            score.panel(words, path)

    def test_joint_menu_identity(self):
        table = np.zeros((1, 3, 41, 4), dtype=np.int64)
        table[0, 2, -1, -1] = 1
        replay, audit = score._rows(table)
        self.assertEqual(audit['merged'], 1)
        self.assertEqual(audit['classes'], 2)
        np.testing.assert_array_equal(replay, table)

    def test_grid_projection_and_recenter(self):
        for mat in (score.F, score.G):
            np.testing.assert_array_equal(mat.T @ mat, np.diag((mat*mat).sum(0)))
        coordinates = score.GRID * (score.SCALE*score.H)
        np.testing.assert_array_equal(score._features(coordinates), score.F * (1 << 30))
        with self.assertRaises(OverflowError):
            score._features(coordinates * 4096)
        # Retain unit-scale changes in scalar, linear and quadratic terms
        # even when the anchor offset and higher moments differ.
        desired = np.zeros((15, 3), dtype=object)
        desired[:, 0] = np.arange(1, 16)
        desired[:5, 1] = [12, 7, 6, 4, 3]
        desired[0, 2] = 8
        empirical = score.F @ desired @ score.G.T
        np.testing.assert_array_equal(score._fit(empirical, empirical), desired*score.UNIT)
        spurious = empirical + score.F[:, 5:6] * 411 + score.G[:, 2]*17
        np.testing.assert_array_equal(score._fit(spurious, empirical), desired*score.UNIT)

    def test_relaxed_grid_minimum(self):
        # At each grid point the minimum of 9*u²-36*x*u lies on the
        # lattice at 2*x. Enumerate a wider integer grid independently.
        x = score.GRID[:, :1]
        y = 9*score.MENU**2-36*x*score.MENU
        raw = y.astype(object)
        fitted = score._fit(raw, raw)
        v = raw.min(axis=1) + score.COST
        d = (score.F*score.F).sum(0)
        expected = (score.F.T @ v + d//2)//d
        expected[0] = 0
        np.testing.assert_array_equal(score._continuation(fitted), expected)
        with self.assertRaises(ValueError):
            score._continuation(-fitted)

    def test_bounded_and_unbounded_audits(self):
        # Every row has its unique optimum at 23 and a half grid units.
        # Reversing the sign makes the more distant endpoint optimal.
        f = np.zeros((15, 3), dtype=object)
        f[0] = [0, -47*score.UNIT, score.UNIT]
        for sign, bounded, peak, fractional, outside in [
                (1, False, 47*32768, 81, 81),
                (1, True, 20*65536, 0, 0),
                (-1, True, 20*65536, 0, 0)]:
            log = dict(backup_points=0, nonintegral_commands=0, outside_motor_range=0,
                       peak_magnitude_subunits=0, max_extrapolation_subunits=0,
                       nonpositive_quadratic_points=0)
            score._continuation(sign*f, bounded=bounded, audit=log)
            self.assertEqual(log['backup_points'], 81)
            self.assertEqual(log['nonintegral_commands'], fractional)
            self.assertEqual(log['outside_motor_range'], outside)
            self.assertEqual(log['peak_magnitude_subunits'], peak)
            self.assertEqual(log['max_extrapolation_subunits'], peak-20*65536)
            self.assertEqual(log['nonpositive_quadratic_points'], 81 if sign < 0 else 0)

    def test_menu_selection_and_overflow_fallback(self):
        policy = score.Score.__new__(score.Score)
        policy.ref = np.zeros((129, 4), dtype=np.int64)
        policy.rows = np.zeros((129, 5, 41), dtype=np.int64)
        policy.rows[:, 1] = score.MENU * (1 << 42)
        policy.bound = 20 * (1 << 42)
        states = np.zeros((3, 4), dtype=np.int64)
        states[:, 0] = [490000, -490000, 0]
        np.testing.assert_array_equal(policy.command(states, 999), [-20, 20, -20])
        with self.assertRaises(ValueError):
            policy.command(states, -1)


if __name__ == '__main__':
    unittest.main()
