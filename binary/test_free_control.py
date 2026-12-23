"""Verify the information boundary and the continuous launch and hold."""
import ast
import inspect
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
from glide_scene import stream
import free_control as ex


class TestControl(TestCase):
    def test_no_path_or_simulator_in_planner(self):
        # A planner receives a callable. Do not let a prior demo slip into its imports.
        tree = ast.parse(inspect.getsource(ex.plan))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module, ('numpy', 'math'))
            if isinstance(node, ast.Import):
                self.assertTrue(all(a.name in ('numpy', 'math') for a in node.names))
            if isinstance(node, ast.Call):
                self.assertNotIn(getattr(node.func, 'id', ''), ('open', '__import__'))
                self.assertNotIn(getattr(node.func, 'attr', ''), ('load', 'loadtxt', 'fromfile'))
        self.assertEqual(ex.plant.DT, ex.plan.DT)

    def test_fit_and_plan_with_simulator_disabled(self):
        p = ex.plant.draw(9300068, 1)
        lengths = ex.plant.LENGTHS[None]
        examples = ex.observations(p, lengths, stream(9300068, 1))
        with patch.object(ex.plant, 'step', side_effect=AssertionError('No true dynamics')):
            m = ex.discover(examples)[0]
            policy = ex.plan.plan(m, 9310001)
        np.testing.assert_allclose(policy['path'][0], ex.DOWN, atol=1e-10)
        np.testing.assert_allclose(policy['path'][-1], 0., atol=1e-10)
        self.assertEqual(policy['gain'].shape, (ex.T+1, 4))
        self.assertLessEqual(np.max(abs(policy['torque'])), 5.)

    def test_frozen_structure_and_paired_probes(self):
        p = ex.plant.draw(9300067, 1)
        rods = ex.plant.LENGTHS[None]
        src = ex.observations(p, rods, stream(9300067, 1))
        coarse = ex.observations(p, rods, stream(9300067, 1), precision=1.)
        np.testing.assert_array_equal(src[0][..., 4], coarse[0][..., 4])
        self.assertFalse(np.array_equal(src[1], coarse[1]))
        m = ex.discover(src)[0]
        before = m.export()
        z, y = ex.observations(p, rods*1.25, stream(9300067, 2), ex.NEW_TRAIN+ex.NEW_VALID)
        fresh = ex.discover((z, y), ex.NEW_TRAIN)
        with patch.object(ex.fit, 'refit', wraps=ex.fit.refit) as refit:
            after = ex.update([m], (z, y))[0]
            ex.update(fresh, (z, y))
            self.assertEqual(refit.call_count, 2)
            for call in refit.call_args_list:
                np.testing.assert_array_equal(call.args[1][0], z[0])
                np.testing.assert_array_equal(call.args[1][1], y[0])
        self.assertEqual(m.export(), before)
        self.assertEqual(after.index, m.index)
        self.assertFalse(np.any(after.weights[m.weights == 0.]))
        self.assertGreater(np.linalg.norm(after.weights-m.weights), .01)

    def test_no_reset_and_torque_accounting(self):
        s, base = '058', 9300011
        params = ex.plant.draw(base, 4)
        rods = np.tile(ex.plant.LENGTHS, (4, 1))
        longer = np.array([1, 1, 0, 0], bool)
        rods *= np.where(longer[:, None], 1.23, .81)
        # An apparent reference ending upright can't move the arm by itself.
        dummy = dict(path=np.zeros((ex.T+1, 4)), torque=np.zeros(ex.T),
                     bias=np.zeros(ex.T+1), gain=np.zeros((ex.T+1, 4)))
        bank = {name: [dummy]*4 for name in ex.ACTIVE[s]}
        trace, rank = {}, Ranker()
        rows = ex.execute(s, base, params, rods, longer, bank, rank, lambda: None, trace)
        self.assertEqual(rank.count, 16*ex.comparisons(s))
        self.assertEqual(rows['settle']['refit'], dict(correct=0, n=16))
        for key in ('shorter', 'longer', 'clean', 'hit'):
            self.assertEqual(rows[key]['refit']['n'], 8)
        for key in ex.METHODS[s]:
            path = np.asarray(trace['paths'][key])
            np.testing.assert_allclose(path[:, 0], np.tile(ex.DOWN, (16, 1)))
            u = np.array(trace['actions'][key])
            stop = np.array(trace['stop'][key])
            self.assertTrue(np.all(stop <= ex.T))
            self.assertFalse(u.any())
            new = ex.plant.step(params[trace['system'], None], rods[trace['system'], None],
                                path[:, :-1], u)
            new[:, ex.SHOVE-1, 2:] += trace['kick']
            mask = np.arange(ex.TOTAL) >= stop[:, None]
            new[mask] = path[:, :-1][mask]
            np.testing.assert_allclose(path[:, 1:], new, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(ex.tilt(np.array([[2*np.pi, 0., 0., 0.]])), 0., atol=1.e-12)


if __name__ == '__main__':
    main()
