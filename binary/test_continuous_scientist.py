"""Check the exploratory continuous-command calculation separately from 024."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

import continuous_scientist as continuous
import scientist_model as sm


class ContinuousTests(unittest.TestCase):
    def test_signed_interpolation_and_equation_extension(self):
        ops = [dict(coef=[3., -3.], denom=4.), dict(coef=[-1.], denom=0.)]
        design = np.stack([sm.evaluate(o) for o in ops])
        bot = SimpleNamespace(curve=np.stack([sm.GRID+.2*design[0]-.4*design[1], sm.GRID]),
                              winner=[0, 1], names=['G1 + G2', 'Linear'])
        z = np.array([[[0., .211, -.211, -.5]], [[0., -.246, .756, 1.]]])
        y = continuous.deploy(bot, ops, z)
        x = z[0]
        expected = x + .2*x*(1-x*x)*(3.-3.*x*x)/(1+4.*x*x)+.4*x*(1-x*x)
        np.testing.assert_allclose(y[0], expected, atol=1e-12)
        np.testing.assert_allclose(y[1], z[1], atol=1e-12)
        grid = np.tile(sm.GRID, (2, 1))
        np.testing.assert_allclose(continuous.deploy(bot, ops, grid), bot.curve, atol=1e-12)

    def test_block_summary(self):
        path = Path(__file__).with_name('scientist-results')/'continuous.json'
        data = json.loads(path.read_text())
        self.assertEqual([b['base'] for b in data['blocks']], list(range(2600000, 2601600, 100)))
        for metric, row in data['results'].items():
            n = 64*(24 if metric.startswith('related') else 8)
            self.assertEqual(row['n'], n*16)
            scores = {k: np.array([b['counts'][metric][k] for b in data['blocks']])
                      for k in row['hits']}
            for k, a in scores.items():
                self.assertTrue(((a >= 0) & (a <= n)).all())
                self.assertEqual(a.sum(), row['hits'][k])
                if k != 'formula':
                    delta = (scores['formula']-a)/n
                    self.assertAlmostEqual(row['paired'][k]['gain'], delta.mean())
                    self.assertAlmostEqual(row['paired'][k]['se'], delta.std(ddof=1)/4)


if __name__ == '__main__':
    unittest.main()
