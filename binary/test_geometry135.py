"""135. Verify the integer concentration test by enumerating minority sets."""
from itertools import combinations
from unittest import TestCase

import numpy as np

import geometry135 as g


def masks(sites, subsets):
    paired = np.zeros((len(subsets), 24, 24), bool)
    minority = np.zeros_like(paired)
    for y, x in sites:
        paired[:, y, x] = True
    for i, selected in enumerate(subsets):
        for j in selected:
            minority[i][sites[j]] = True
    return paired, minority


class Geometry(TestCase):
    def test_exact_moments_and_flags(self):
        sites = [(0, 0), (23, 21), (0, 2), (6, 8), (6, 9), (3, 2), (5, 5), (21, 3)]
        for w in range(len(sites)+1):
            def near(i, j):
                distances = [abs(a-b) for a, b in zip(sites[i], sites[j])]
                return max(min(d, 24-d) for d in distances) <= 3
            edges = [(i, j) for i, j in combinations(range(w), 2) if near(i, j)]
            wedges = sum(bool(set(e) & set(f)) for e, f in combinations(edges, 2))
            for m in range(w+1):
                sets = list(combinations(range(w), m))
                hits = [sum(i in selected and j in selected for i, j in edges) for selected in sets]
                n, s, q = len(sets), sum(hits), sum(x*x for x in hits)
                den, first, second = g._moments(w, m, len(edges), wedges)
                self.assertEqual((n*first, n*second), (den*s, den*q))
                result = g.statistics(*masks(sites[:w], sets))
                np.testing.assert_array_equal(result['hits'], hits)
                np.testing.assert_array_equal(result['edges'], len(edges))
                np.testing.assert_array_equal(result['wedges'], wedges)
                flags = [n*h > s and (n*h-s)**2 > 9*(n*q-s*s) for h in hits]
                np.testing.assert_array_equal(result['clustered'], flags)

    def test_exact_three_sigma_boundary(self):
        # One edge. Selecting its two endpoints from five has probability
        # 1/10 and exactly meets the boundary. From six it exceeds it.
        sites = [(0, 0), (21, 21), (4, 0), (8, 0), (12, 0), (16, 0)]
        for n in (5, 6):
            result = g.statistics(*masks(sites[:n], [(0, 1), (0, 2)]))
            np.testing.assert_array_equal(result['edges'], [1, 1])
            np.testing.assert_array_equal(result['clustered'], [n == 6, False])

    def test_dense_and_empty(self):
        k = np.ones((3, 24, 24), bool)
        m = k.copy()
        m[1] = False
        m[2, 12:] = False
        result = g.statistics(k, m)
        for key in ('edges', 'hits', 'wedges'):
            self.assertEqual(result[key].dtype, np.int64)
        self.assertEqual(result['clustered'].dtype, np.bool_)
        np.testing.assert_array_equal(result['edges'], 576*24)
        np.testing.assert_array_equal(result['wedges'], 576*48*47//2)
        np.testing.assert_array_equal(result['clustered'], [False, False, True])
        for arr in g.statistics(k[:0], m[:0]).values():
            self.assertEqual(arr.shape, (0,))

    def test_invalid_inputs(self):
        a = np.zeros((2, 24, 24), bool)
        for args in [(a, ~a), (a[0], a[0]), (a[:, :20], a[:, :20]), (a, a[:1]),
                     (a.astype(int), a), (a, a.astype(int))]:
            with self.assertRaises(ValueError):
                g.statistics(*args)
