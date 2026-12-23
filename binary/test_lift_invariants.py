"""Check the exploratory cross-system law, including exact counterexamples."""
from fractions import Fraction as F
import json
from pathlib import Path
import unittest

import lift_invariants as lift


HERE = Path(__file__).resolve().parent


def unpack(obj):
    names = [''.join(x) or '1' for x in lift.TERMS]
    return [{names.index(key): F(value) for key, value in obj['formula'][name].items()}
            for name in lift.mathlab.BASIS]


class FamilyTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((HERE/'batch-results'/'family.json').read_text())
        self.rule = unpack(self.data)

    def test_exact_grid(self):
        self.assertEqual(lift.verify_family(self.rule), 5625)

    def test_false_coefficient(self):
        self.rule[3][0] = F(1, 10**20)
        with self.assertRaises(ValueError):
            lift.verify_family(self.rule)

    def test_trivial_and_out_of_basis(self):
        with self.assertRaises(ValueError):
            lift.verify_family([{}]*5)
        self.rule[1][len(lift.TERMS)] = F(1)
        with self.assertRaises(ValueError):
            lift.verify_family(self.rule)

    def test_unseen_rational_motion(self):
        b, c, d, f = F(5, 13), F(4, 3), F(-7, 9), F(1, 27)
        e = 1+b*d
        p, q, r, u, v = lift.apply(self.rule, (b, c, d, e, f))
        self.assertEqual(p, d)
        def h(x, y):
            return p*x*x+q*x*y+r*y*y+u*x+v*y
        x, y = F(32, 45), F(-111, 13)
        for _ in range(9):
            a, z = x+b*y+c, d*x+e*y+f
            self.assertEqual(h(a, z), h(x, y))
            self.assertNotEqual(h(a, z+F(1, 10**9)), h(x, y))
            x, y = a, z

    def test_rebuild_from_published_counts(self):
        source = HERE.parent/'results'/'030-identity-check'/'summary.json'
        self.assertEqual(lift.derive(json.loads(source.read_text())), self.data)


if __name__ == '__main__':
    unittest.main()
