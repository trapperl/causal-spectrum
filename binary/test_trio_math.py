"""Independent checks for numerical discovery, exact certificates and challenges."""
from fractions import Fraction as F
import json
import unittest

import numpy as np

from batch_experiment import Ranker
import trio_math as m


BASE = 5107400


class Discovery(unittest.TestCase):
    def test_counts_and_exports(self):
        for study in m.STUDIES:
            rank = Ranker()
            totals, model = m.run(study, BASE, 16, rank, lambda: None)
            self.assertEqual(rank.count, 16*m.comparisons(study))
            model = json.loads(json.dumps(model, allow_nan=False))
            self.assertTrue(m.verify_model(study, model))
            self.assertEqual(totals.keys(), m.GROUPS[study].keys())
            for g, methods in totals.items():
                self.assertEqual(set(methods), set(m.GROUPS[study][g]))
                for row in methods.values():
                    self.assertEqual(row['n'], 16)
                    self.assertIn(row['correct'], range(17))
            if study == '036':
                self.assertTrue(m.verify_proofs(BASE, model['proofs'], totals))
                self.assertGreater(totals['proved']['quartic']['correct'], 8)
                self.assertEqual(totals['proved']['quadratic']['correct'], 0)
                model['totals']['proved']['quartic']['correct'] = 0
            else:
                model['rate'] = float('inf')
            with self.assertRaises(ValueError):
                m.verify_model(study, model)

    def test_affine_determinant(self):
        a = m._linear(BASE, 16)
        rng = m.stream(BASE, 101)
        c = rng.normal(size=(16, 2))
        x = rng.normal(size=(16, 21, 2))
        coeff = m._area(a, c)
        def h(z):
            return ((m._basis(z)-m._basis(c[:, None]))*coeff[:, None]).sum(2)
        y = m._affine(x, a, c)
        np.testing.assert_allclose(h(x), np.linalg.det(np.stack([x-c[:, None], y-c[:, None]], -1)),
                                   atol=1.e-12)
        np.testing.assert_allclose(h(y), h(x)*np.linalg.det(a)[:, None], atol=1.e-12)
        self.assertTrue((np.linalg.det(a) < 1.).all())

    def test_grid_recovers_rate(self):
        a = np.array([[[.6, -.5], [.9, .6]]])
        c = np.array([[.1, .3]])
        rng = m.stream(BASE, 102)
        train, val = rng.uniform(-1., 1., (2, 1, 40, 2))
        data = [m._basis(z) for x in (train, val) for z in (x, m._affine(x, a, c))]
        rate, w, _ = m._fit_rate(*data, m.RATES, Ranker(), center=True)
        np.testing.assert_allclose(rate, np.linalg.det(a))
        np.testing.assert_allclose(w, m._area(a, c)/.9, atol=1.e-12)

    def test_fraction_scale_and_hidden_shear(self):
        # Derive an independent witness only for this test by pulling back
        # det(z, Lz) with z=(x, y+k*x*x/2). Search never sees this expression.
        for matrix in m._warps(BASE, 16).tolist():
            p, q, s, t, k = matrix
            w = [4*s, 4*(t-p), -4*q, 2*k*(t-p), -4*q*k, 0, 0,
                 -q*k*k, 0, 0, 0, 0]
            rate = p*t-q*s
            self.assertTrue(m.certified(matrix, rate, w))
            self.assertFalse(m.certified(matrix, rate+1, w))
            self.assertFalse(m.certified(matrix, rate, w[:-1]+[1]))
            u, v = 19, -11
            x = F(u, 12)
            y = F(v, 12)-F(k, 2)*x*x
            exact = sum(c*x**a*y**b for c, (a, b) in zip(w, m.POWERS))
            self.assertEqual(exact, F(m._scaled(w, u, v, k, 12), 288**4))

    def test_reject_bad_witnesses(self):
        for bad in ([0]*12, [1.]*12, [True]*12, [1]*11):
            with self.assertRaises(ValueError):
                m.certified([8, -4, 5, 11, -2], 108, bad)
        for rows in ([], [[1]], [[104]*29], [[False]*29]):
            with self.assertRaises(ValueError):
                m.verify_proofs(BASE, rows, {})

    def test_challenge_and_twin(self):
        m0 = m._linear(BASE, 16)
        x, r, w = m._challenge(m0, BASE, Ranker())
        np.testing.assert_allclose(np.linalg.norm(x[:, :3], axis=2), .72)
        np.testing.assert_allclose(x[:, 3], .2*x[:, 2])
        noise = np.zeros((9, 16, 1, 2))
        normal, _ = m._trials(x, m0, None, r, w, noise)
        changed, exposed = m._trials(x, m0, np.tile([1., 0.], (16, 1)), r, w, noise)
        self.assertLess(normal.max(), 1.e-12)
        self.assertFalse(exposed[:, -1].any())
        np.testing.assert_array_equal(normal[~exposed], changed[~exposed])
        self.assertTrue((changed[exposed] > .05).any())


if __name__ == '__main__':
    unittest.main()
