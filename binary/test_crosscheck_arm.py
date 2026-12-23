"""Checks for the post-run transfer from the recovered family to the arm."""
from fractions import Fraction as F
import json
import unittest

import numpy as np

import crosscheck_arm as link


class Crosscheck(unittest.TestCase):
    def test_determinant(self):
        # Include translated maps with a nonunit upper-left entry.
        x, y, c, f = F(3, 11), F(-2, 7), F(4, 5), F(-13, 8)
        for a, b, d in [(1, F(1, 7), F(2, 3)), (F(2, 9), F(-1, 2), F(1, 11))]:
            e = (1+b*d)/a

            def t(x, y):
                return a*x+b*y+c, d*x+e*y+f

            def area(x, y):
                u, v = t(x, y)
                return (x-c)*v-(y-f)*u

            self.assertEqual(area(*t(x, y)), area(x, y))
            if a == 1:
                p, q, r, u, v = link.lift.apply(link.load_rule(), (b, c, d, e, f))
                self.assertEqual(area(x, y), p*x*x+q*x*y+r*y*y+u*x+v*y)

    def test_undamped(self):
        b = np.array([18.5, 24., 26.3])
        c = np.zeros_like(b)
        path = link.linear(b, c, .9, 250)
        q, v = np.moveaxis(path, -1, 0)
        values = link.from_rule(link.load_rule(), path, b)
        np.testing.assert_allclose(values, v*v+b[:, None]*(q*q-link.H*v*q), atol=1e-13)
        self.assertLess(link.max_error(values).max(), 1e-12)
        self.assertGreater(link.max_error(v*v+b[:, None]*q*q).min(), .01)

    def test_drag(self):
        b, c = np.array([19., 28.]), np.array([.2, 1.75])
        path = link.linear(b, c, .1, 250)
        values = link.decay_form(path, b, c)
        self.assertLess(link.max_error(values, (1-link.H*c)[:, None]).max(), 1e-12)
        self.assertGreater(link.max_error(values).min(), .4)

    def test_rebuild_and_limits(self):
        saved = json.loads((link.HERE/'batch-results'/'arm-drift.json').read_text())
        data = link.audit()
        self.assertEqual(data.keys(), saved.keys())
        for key in data.keys()-{'errors'}:
            self.assertEqual(data[key], saved[key])
        err = data['errors']
        self.assertEqual(err.keys(), saved['errors'].keys())
        for name, scores in err.items():
            self.assertEqual(scores.keys(), saved['errors'][name].keys())
            for metric, values in scores.items():
                for stat, value in values.items():
                    self.assertAlmostEqual(value, saved['errors'][name][metric][stat], delta=1e-10)
        self.assertLess(err['small']['recovered']['median'], .001)
        self.assertGreater(err['large']['recovered']['median'], .05)
        self.assertGreater(err['small_drag']['recovered']['median'], .90)


if __name__ == '__main__':
    unittest.main()
