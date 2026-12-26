"""Independent checks of probe budgets and predicted discriminability."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import identify_probe as probe
import pend_discover


def maps():
    # Use independently linearized test bodies. The planner itself never
    # sees the physical parameters or the simulator.
    d = 1.e-16j*np.eye(5)
    trials = [(1., 1., 1., .45), (.55, 1., 1., .45), (1., .68, 1., .45),
              (1., 1., 2.1, .45), (1., 1., 1., 1.05)]
    return np.stack([
        pend_discover.step(np.array([load, .28*drag, .1*drag]), pend_discover.LENGTHS,
                           d[:, :4], motor*d[:, 4], gravity=9.81*field).imag.T*1.e16
        for field, motor, drag, load in trials])


def gains(matrices):
    values = []
    q = np.diag([60., 35., .8, .6])
    for matrix in matrices:
        a, b = matrix[:, :4], matrix[:, 4]
        p = q
        for t in range(141):
            k = -(b@p@a)/(.03+b@p@b)
            p = q+(a+np.outer(b, k)).T@p@(a+np.outer(b, k))+.03*np.outer(k, k)
        values.append(k)
    return np.array(values)


def direct_score(models, policy, cause, pulse):
    # Fit each rival separately on each sensor window, with no vectorized
    # slicing or Gram-matrix shortcut.
    z = np.zeros(4)
    legal = np.arange(-20, 21)/4
    residuals, tilts = [], []
    for t in range(48):
        request = z@policy[cause]+(-1)**(t//12)*pulse[t % 12]
        fixed = np.floor(np.clip(request, -5., 5.)*8192+.5)
        action = legal[abs(fixed-8192*legal).argmin()]
        tilts.append(np.max(abs(z[:2].cumsum())))
        forecasts = models@np.r_[z, action]
        z = forecasts[cause]
        residuals.append(np.cumsum(forecasts[1:, :2]-forecasts[:1, :2], axis=1))
    d = np.diff(np.eye(11), 2, axis=0)
    covariance = np.kron(d@d.T+.003*np.eye(9), np.eye(2))
    scores = []
    for last in range(36, 48):
        x = np.asarray(residuals[last-8:last+1]).transpose(1, 0, 2).reshape(4, 18)
        scores_here = []
        for j in range(4) if cause == 0 else [cause-1]:
            for k in range(4):
                if k == j:
                    continue
                inv = np.linalg.solve(covariance, x[k])
                factor = (x[j]@inv)/(x[k]@inv)
                diff = x[j]-x[k]*factor
                scores_here.append(diff@np.linalg.solve(covariance, diff))
        scores.append(np.log1p(min(scores_here)/.00045**2))
    return np.mean(scores)/(1+(max(tilts[28:])/.04)**4)


class Probe(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrices = maps()
        cls.gains = gains(cls.matrices)

    def test_budget_and_selection(self):
        candidates = probe.candidates()
        self.assertEqual(candidates.shape, (45, 12))
        self.assertEqual(len(np.unique(candidates, axis=0)), 45)
        np.testing.assert_array_equal(candidates[0], [1.5]+[0.]*11)
        np.testing.assert_array_equal(candidates*4, (candidates*4).round())
        np.testing.assert_array_equal((candidates**2).sum(1), 1.5**2)
        with patch.object(pend_discover, 'step', side_effect=AssertionError):
            selected = probe.plan(self.matrices, self.gains)
        scores = probe.scores(self.matrices, self.gains, candidates)
        np.testing.assert_array_equal(selected, candidates[scores.argmax(1)])
        self.assertTrue((scores.max(axis=1) > scores[:, 0]).all())
        self.assertGreater(len(np.unique(selected, axis=0)), 1)

    def test_independent_score(self):
        selected = probe.plan(self.matrices, self.gains)
        actual = probe.scores(self.matrices, self.gains, selected).diagonal()
        expected = [direct_score(self.matrices, self.gains, j, pulse)
                    for j, pulse in enumerate(selected)]
        np.testing.assert_allclose(actual, expected, atol=1.e-10)

    def test_uninformative_models(self):
        identical = np.repeat(self.matrices[:1], 5, axis=0)
        uniform = np.repeat(self.gains[:1], 5, axis=0)
        scores = probe.scores(identical, uniform, probe.candidates())
        np.testing.assert_array_equal(scores, 0.)
        with self.assertRaises(ValueError):
            probe.plan(self.matrices, self.gains[:4])
        with self.assertRaises(ValueError):
            probe.plan(identical, np.full((5, 4), np.nan))
