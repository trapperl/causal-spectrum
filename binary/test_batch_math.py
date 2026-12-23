"""Independent controls for the combination, invariant and proof experiments."""
from fractions import Fraction
import json
import unittest

import numpy as np

import batch_experiment as batch
import batch_math as m


BASE = 2811100


class MathTests(unittest.TestCase):
    def test_contract_and_counts(self):
        for study in m.STUDIES:
            r, _ = batch.block(study, BASE, 16)
            self.assertEqual(r['comparisons'], 16*(625+m.comparisons(study)))
            self.assertEqual(len(r['scores']), len(batch.columns(study)))
            self.assertLess(len(json.dumps(r['model'], allow_nan=False)), 32768)
            for group, row in r['totals'].items():
                expected = 1200 if group == 'close' else 8 if group == 'compact' else 16
                self.assertEqual({v['n'] for v in row.values()}, {expected})

    def test_combination_is_an_odd_function(self):
        x = m._design(m.stream(BASE, 7), 16, 5)
        w = np.arange(12)
        raw = x[0] @ w
        u, v = x[0, :, :2].T
        np.testing.assert_allclose(m.combine(u, v, w), raw)
        np.testing.assert_allclose(m.combine(-u, -v, w), -raw)
        self.assertEqual(len(set(m.SUPPORTS)), 56)
        with self.assertRaises(ValueError):
            m.combine(u, v, w[:6])

    def test_search_can_discover_pure_and_cross_terms(self):
        rng = m.stream(BASE, 0)
        x, val = [m._design(rng, 16, k) for k in (12, 6)]
        rule = np.zeros(12)
        rule[[0, 1, 2, 4]] = [.35, .4, -.4, .45]
        w = m._mix_fit(x, x @ rule, val, val @ rule, batch.Ranker())
        self.assertTrue(((w[:, 0] != 0) == (rule != 0)).all())
        self.assertTrue((w[:, 1, 2:] == 0).all())

    def test_traces_obey_the_hidden_quadratic(self):
        maps, center, exact, _ = m._motions(BASE, 32)
        p = m._paths(BASE, 32, maps, 7, 25, 0.)
        values = (m._lift(p)*exact[:, None, None]).sum(3)
        np.testing.assert_allclose(values-values[:, :, :1], 0., atol=1e-10)
        self.assertTrue((abs(exact).max(1) > 0).all())
        damp = .95*maps
        damp[:, :, 2] += .05*center
        y = m._paths(BASE, 32, damp, 7, 25, 0.)
        self.assertGreater(abs(m._variation(exact[:, None], m._lift(y))).max(), .1)

    def test_constant_is_rejected(self):
        shift = m._variation(np.zeros((8, 1, 5)), np.ones((8, 3, 4, 5)))
        self.assertTrue((shift == 100).all())
        with self.assertRaises(ValueError):
            m.certificate(m._maps(BASE, 1)[0], 72, [0]*5)

    def test_certificate_matches_fraction_arithmetic(self):
        rng = m.stream(BASE, 100)
        for _ in range(24):
            matrix = rng.integers(-10, 11, (2, 3)).tolist()
            w = rng.integers(-120, 121, 5).tolist()
            d = int(rng.integers(1, 31))
            coeff = m.certificate(matrix, d, w)
            x, y = map(int, rng.integers(-4, 5, 2))
            def h(v, x, y):
                a, b, c, r, s = v
                return a*x*x+b*x*y+c*y*y+r*x+s*y
            p, q = [Fraction(a*x+b*y+c, d) for a, b, c in matrix]
            self.assertEqual(h(coeff[:5], x, y)+coeff[5], d*d*(h(w,p,q)-h(w,x,y)))

    def test_proof_and_near_miss(self):
        m0 = [[1, 1, 0], [-1, 0, 0]]
        proof = dict(matrix=m0, weights=[1,1,1,0,0], terms=list(m.BASIS),
                     denominator=1, residue=[0]*6)
        self.assertTrue(m.verify_proof(proof))
        altered = np.asarray(m0)*65536
        altered[0, 0] += 1
        self.assertFalse(m.verify_proof(dict(proof, matrix=altered, denominator=65536)))
        self.assertFalse(m.verify_proof(dict(proof, weights=[1,1,1,0,1])))
        self.assertFalse(m.verify_proof(dict(proof, residue=[1]*6)))
        with self.assertRaises(ValueError):
            m.certificate(m0, 1., proof['weights'])

    def test_export_verifies_as_reported(self):
        _, proof = m.run('030', BASE, 16, batch.Ranker(), lambda: None)
        self.assertEqual(m.verify_proof(json.loads(json.dumps(proof))), proof['proved'])


if __name__ == '__main__':
    unittest.main()
