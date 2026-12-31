"""Check the discovery diagnostic against independent FP64 least squares."""

import json
import unittest

import numpy as np

from .span import Span


class SpanTests(unittest.TestCase):
    def test_compares_omitted_partner_and_full_span(self):
        e = np.eye(4, dtype=np.float32)
        x = e[:, [0, 1, 0, 2, 2, 1]]
        old = x.copy()
        span = Span(x, np.arange(6), [3, 4])
        t = np.column_stack((3 * e[:, 0], 4 * e[:, 1]))
        report = span.measure(2, [2], t)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        for name, rank, residual in (("pinned", 1, 1.), ("current", 1, .8), ("all", 3, 0.)):
            self.assertEqual(report[name + "_rank"], rank)
            self.assertAlmostEqual(report[name + "_residual"], residual, places=14)
        np.testing.assert_array_equal(x, old)

    def test_mixed_cut_order_and_singular_sites(self):
        rng = np.random.default_rng(179)
        x = rng.normal(size=(21, 80)).astype(np.float32)
        x[-4:] = x[:4]
        x[:, 15:20] = -2 * x[:, :5]
        x[:, 65:] = 0
        order = rng.permutation(x.shape[1])
        pinned = order[-6:]
        span = Span(x, order, pinned)
        for cut in (74, 68, 65, 39, 39, 2, 73, 24, 1):
            ids = order[cut:cut+12]
            target = rng.normal(size=(len(x), 11))
            report = span.measure(cut, ids, target)
            for name, cols in (("pinned", pinned), ("current", ids), ("all", order[cut:])):
                z = x[:, cols].astype(float)
                fit, _, rank, _ = np.linalg.lstsq(z, target, rcond=None)
                expected = np.linalg.norm(z @ fit - target) / np.linalg.norm(target)
                self.assertEqual(report[name + "_rank"], rank)
                self.assertAlmostEqual(report[name + "_residual"], expected, places=12)

    def test_rank_and_nearly_exact_residual(self):
        # The 1e-10 residual disappears in ||T||^2 - ||Q.T @ T||^2.
        x = np.diag([1., 1e20, 1e-20, 0.]).astype(np.float32)
        span = Span(x, np.arange(4), [3])
        t = np.array([[1e-10], [1.], [0.], [0.]])
        report = span.measure(1, [1, 2], t)
        self.assertEqual(report["pinned_rank"], 0)
        self.assertEqual(report["pinned_residual"], 1.)
        self.assertEqual(report["all_rank"], 2)
        for name in ("all", "current"):
            self.assertAlmostEqual(report[name + "_residual"], 1e-10, delta=1e-15)
        zero = span.measure(1, [], t * 0)
        for name in ("all", "current", "pinned"):
            self.assertEqual(zero[name + "_residual"], 0.)

    def test_saturated_span_and_empty_subsets(self):
        x = np.tile(np.eye(2), 3)
        span = Span(x, np.arange(6), [])
        a = span.measure(3, [], x)
        self.assertEqual(a["current_residual"], 1.)
        self.assertEqual(a["pinned_residual"], 1.)
        self.assertEqual(a["all_rank"], 2)
        self.assertEqual(a["all_residual"], 0.)

    def test_invalid_inputs(self):
        x = np.eye(4)
        for order in ([0, 1, 2], [0, 1, 1, 3], [0, 1, 2, -1], np.arange(4.)):
            with self.assertRaises(ValueError):
                Span(x, order, [2])
        for data in (x[:0], x[0], x * np.nan):
            with self.assertRaises(ValueError):
                Span(data, np.arange(4), [2])
        span = Span(x, np.arange(4), [2])
        for cut, ids in ((0, [2]), (3, [3]), (2, [1]), (1, [2, 2]), (1, [4])):
            with self.assertRaises(ValueError):
                span.measure(cut, ids, x)
        for target in (x[:2], x[:, :0], x * np.nan, x[0]):
            with self.assertRaises(ValueError):
                span.measure(1, [], target)
