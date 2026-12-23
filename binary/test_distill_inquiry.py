"""Validate the learned equation and the numerical claims in the player."""
import json
from pathlib import Path
import unittest

import numpy as np

from distill_inquiry import GRID, analyze, discover, normalized, recording, solve
from check_distilled import lift


HERE = Path(__file__).resolve().parent


class Distill(unittest.TestCase):
    def test_rescaling(self):
        a = normalized(dict(u=[2., 1.], b=[3., .25], c=4))
        b = normalized(dict(u=[-3., 6.], b=[-.75, 9.], c=4))
        np.testing.assert_allclose(a, b, atol=1e-12)
        self.assertAlmostEqual(a[-1], 1.)
        self.assertEqual(a[0], 0.)

    def test_integration_and_odd_reflection(self):
        curve = solve([dict(z=0, y=0, weight=2.), dict(z=0, y=2, weight=-2.)])
        np.testing.assert_allclose(curve, np.tanh(2*GRID), atol=1e-9)
        x = np.zeros((5, 12))
        x[:, 10] = np.linspace(-1., 1., 5)
        y = lift(x, 1, curve)
        np.testing.assert_allclose(y[:, 10], np.tanh(2*x[:, 10]), atol=1e-9)
        np.testing.assert_array_equal(y[:, :10], x[:, :10])

    def test_hidden_answers_and_second_half_do_not_enter_discovery(self):
        rows = recording(HERE/'inquiry-lab.html')
        blind = [dict(refinement=r['refinement']) for r in rows]
        self.assertEqual(analyze(rows), analyze(blind))
        rule = discover([r['refinement'] for r in blind[:256] if r['refinement']], True)
        blind[256:] = blind[:256]
        checked = analyze(blind)
        self.assertEqual(checked['median']['terms'], rule['terms'])
        self.assertEqual(checked['median']['candidates'], 55)
        self.assertEqual([(t['z'], t['y']) for t in rule['terms']], [(0, 0), (0, 2)])
        a, b = [t['weight'] for t in rule['terms']]
        self.assertAlmostEqual(np.sqrt(-a*b), 3.983428, places=5)
        self.assertAlmostEqual(np.sqrt(-a/b), .995916, places=5)

    def test_secondary_totals(self):
        data = json.loads((HERE/'inquiry-results'/'fresh.json').read_text())
        blocks = data['blocks']
        self.assertEqual([d['base'] for d in blocks], list(range(2075000,2076600,100)))
        for key in ['saturated','other']:
            for method, count in data[key]['hits'].items():
                scores = np.array([d[key][method] for d in blocks])
                n = data[key]['forecasts']//16
                self.assertTrue(((scores >= 0) & (scores <= n)).all())
                self.assertEqual(sum(scores), count)
                if method != 'median':
                    delta = (np.array([d[key]['median'] for d in blocks])-scores)/n
                    self.assertAlmostEqual(delta.mean(), data[key]['median_gains'][method]['gain'])
                    self.assertAlmostEqual(delta.std(ddof=1)/4, data[key]['median_gains'][method]['se'])
        self.assertEqual(data['saturated']['hits'],
                         dict(sparse=748, pooled=946, median=990, rational=980))


if __name__ == '__main__':
    unittest.main()
