"""Independent checks of the budget, the walk, and the limits of a local fit."""
import unittest

import numpy as np

from ..qwen177.source import LAYER, TENSOR_BYTES
from ..qwen180.gate import Gate
from .shared import GROUPS, LIMIT, RANK, factors, payload, response_table


def bf16(x):
    """Emulate BF16 nearest-even rounding of the small finite FP32 fixtures."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    high = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return high.view(np.float32)


class SharedTests(unittest.TestCase):
    def test_geometry(self):
        used = [key for group in GROUPS for key in group]
        self.assertCountEqual(used, [k for k, v in LAYER.items() if len(v) == 2])
        self.assertEqual(TENSOR_BYTES - 64 * 3 * 2 * 5120 * 25600, 15_192_598_528)
        self.assertEqual(TENSOR_BYTES - 64 * 3 * 2 * 5120 * 24064, 18_212_497_408)
        self.assertEqual(payload(), (3_113_003_008, 14_692_646_912))
        self.assertEqual(RANK, 992)
        self.assertEqual(LIMIT - sum(payload()), 447_961_088)
        self.assertEqual(sum(payload(1024)) - LIMIT, 25_995_264)

    def test_lift_matches_literal_walk(self):
        weight = np.array([[4, -2, 1], [-1, 0, -3], [2, -5, 2], [-4, -3, 0]])
        x = np.array([[1, 0, 0], [1, -1, 2], [-1, 3, 1]])
        y = weight @ x.T
        p, n = np.maximum(y, 0), np.maximum(-y, 0)
        m = np.block([[p, n], [n, p]])
        row = m.sum(axis=1)
        w = (m / row[:, None]) @ (m.T / m.sum(axis=0)[:, None])
        sym = np.sqrt(row[:, None] / row) * w
        eye = np.eye(len(weight))
        j = np.vstack((eye, -eye)) / np.sqrt(2.)
        b, _, _ = response_table(x, weight, shared=True)
        np.testing.assert_allclose(sym @ j, j @ (b @ b.T), atol=1e-14)

    def test_minimum_error_for_both_metrics(self):
        rng = np.random.default_rng(181)
        x = rng.normal(size=(17, 8))
        a = rng.normal(size=(10, 8))
        for shared in (False, True):
            left, right, tail = factors(x, a, 3, shared=shared)
            y = a @ x.T
            r = np.sqrt(abs(y).sum(1)) if shared else np.ones(10)
            c = np.sqrt(abs(y).sum(0)) if shared else np.ones(17)
            b = y / r[:, None] / c
            eigen = np.linalg.eigvalsh(b @ b.T)
            self.assertAlmostEqual(tail**2, eigen[:-3].sum())
            predicted = left @ (right @ x.T)
            self.assertAlmostEqual(np.linalg.norm((y-predicted) / r[:, None] / c), tail)

    def test_shared_computation_without_proportional_rows(self):
        t = np.arange(1, 9, dtype=float)
        a = 1 + np.outer(t, t)
        for i in range(8):
            for j in range(i):
                self.assertNotEqual(a[i, 0]*a[j, 1], a[i, 1]*a[j, 0])
        left, right, tail = factors(np.eye(8), a, 2)
        self.assertEqual(left.size + right.size, a.size // 2)
        self.assertLess(tail, 1e-14)
        np.testing.assert_allclose(left @ right, a, atol=1e-12, rtol=0.)

    def test_bf16_coordinates_and_intermediate_rounding(self):
        t = np.arange(1, 9, dtype=np.float32)
        a = 1 + np.outer(t, t)
        x = np.eye(8, dtype=np.float32)
        left, right, _ = factors(x, a, 2)

        def evaluate(l, r, sample):
            return bf16(bf16(l) @ bf16(bf16(r) @ sample))

        self.assertEqual(np.count_nonzero(evaluate(left, right, x) != a), 21)
        # Express the two shared values in the coordinates of the end rows.
        q = left[[0, -1]]
        l2 = np.linalg.solve(q.T, left.T).T
        r2 = q @ right
        np.testing.assert_allclose(l2 @ r2, a, atol=1e-12, rtol=0.)
        np.testing.assert_array_equal(evaluate(l2, r2, x), a)
        # Passing every basis input still cannot certify the rounded program.
        self.assertEqual(np.count_nonzero(evaluate(l2, r2, t) != bf16(a @ t)), 5)

    def test_many_histories_can_hide_a_missing_direction(self):
        t = np.linspace(-1., 1., 2048)
        x = np.column_stack((np.ones_like(t), t, 0*t))
        a = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 10]])
        left, right, tail = factors(x, a, 2)
        self.assertLess(tail, 1e-13)
        np.testing.assert_allclose(x @ a.T, (x @ right.T) @ left.T, atol=1e-12)
        new = np.array([[1., 8., 1.]])
        self.assertEqual((new @ a.T).argmax(), 2)
        self.assertEqual(((new @ right.T) @ left.T).argmax(), 1)
        with self.assertRaisesRegex(ValueError, "insufficient observed rank"):
            factors(x, a, 3)

    def test_correct_winners_can_still_fail_forecast(self):
        # Constructed illustration, deliberately selected for differing winners.
        a = np.array([[3, 4, 6, 1], [6, -1, 2, 2], [3, 6, -7, 1]], float)
        original = a.T.astype(np.float32)
        gate = Gate(original, [original]*16)
        for shared, matches in ((True, 4), (False, 2)):
            left, right, _ = factors(np.eye(4), a, 2, shared=shared)
            predicted = (left @ right).T.astype(np.float32)
            self.assertEqual(sum(predicted.argmax(1) == original.argmax(1)), matches)
            _, veto = gate.audit(predicted, original.argmax(1))
            self.assertTrue(veto.all())

    def test_reject_unsupported_inputs(self):
        x = np.eye(3)
        for a in (np.zeros((1, 3)), x[:2], np.full_like(x, np.nan), np.eye(2)):
            with self.assertRaises(ValueError):
                factors(x, a, 1)
        for k in (-1, 0, 4, True):
            with self.assertRaises(ValueError):
                factors(x, x, k)
