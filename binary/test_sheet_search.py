"""Independent checks of formula search on partial and complete observations."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

import sheet_search as solver


def brute(table, rows, goal):
    t, x, y = table.tolist(), rows.tolist(), goal.tolist()
    choices = list(product(range(6), range(3), range(3)))
    best = answer = None
    count = 0
    for d, e, top in product(choices, choices, range(6)):
        failed = missing = 0
        for row, target in zip(x, y):
            u = t[d[0]][row[d[1]]][row[d[2]]]
            v = t[e[0]][row[e[1]]][row[e[2]]]
            final = 4 if 4 in (u, v) else t[top][u][v]
            if final == 4:
                missing += 1
            elif final != target:
                failed += 1
        key = (failed, missing)
        if best is None or key < best:
            best, count = key, 1
            answer = [d, e, (top, 3, 4)]
        elif key == best:
            count += 1
    return answer, (*best, count)


def examples(n=4):
    rng = np.random.default_rng(73499)
    return (rng.integers(5, size=(n, 6, 4, 4), dtype=np.uint8),
            rng.integers(4, size=(n, 16, 3), dtype=np.uint8),
            rng.integers(4, size=(n, 16), dtype=np.uint8))


class SheetSearchTests(unittest.TestCase):
    def test_scalar_enumeration_and_order(self):
        t, x, y = examples()
        t[0] %= 4
        t[1, :3] = 4
        t[2, 3:] = t[2, :3]
        expected = list(zip(*(brute(*args) for args in zip(t, x, y))))
        p, stats = solver.search(t, x, y)
        for actual, ref in zip((p, stats), expected):
            self.assertEqual(actual.dtype, np.int64)
            np.testing.assert_array_equal(actual, ref)

    def test_all_unknown_constant_and_mismatch_priority(self):
        t, x, y = examples()
        t[0] = 4
        t[1:3] = 0
        y[1] = 0
        y[2] = 3
        # Even one known contradiction loses to a wholly unknown program.
        t[3] = 0
        t[3, 5] = 4
        y[3] = 0
        y[3, 0] = 1
        p, stats = solver.search(t, x, y)
        np.testing.assert_array_equal(stats[:3], [
            (0, 16, 17496), (0, 0, 17496), (16, 0, 17496)])
        np.testing.assert_array_equal(stats[3], (0, 16, 17496 - 45*45*5))
        np.testing.assert_array_equal(p[0], [(0,0,0), (0,0,0), (0,3,4)])
        np.testing.assert_array_equal(p[3], [(0,0,0), (0,0,0), (5,3,4)])

    def test_chunk_independence_and_noncontiguous_inputs(self):
        t, x, y = examples(solver.CHUNK + 1)
        a, b = solver.search(t[::-1], x[::-1], y[::-1])
        for i in (0, 1, 31, 32):
            p, stats = solver.search(t[i:i+1], x[i:i+1], y[i:i+1])
            np.testing.assert_array_equal(a[-i-1], p[0])
            np.testing.assert_array_equal(b[-i-1], stats[0])
        a, b = solver.search(*examples(0))
        self.assertEqual((a.shape, b.shape), ((0, 3, 3), (0, 3)))

    def test_bad_inputs_and_smoke_mismatch(self):
        t, x, y = examples()
        for inputs in [(t[1:], x, y), (t[:, :-1], x, y), (t, x[:, 1:], y),
                       (t * 2, x, y), (t, x, y.astype(float)), (t, x, y + 4),
                       (t.astype(int) - 1, x, y)]:
            with self.assertRaises(ValueError):
                solver.search(*inputs)
        with patch('sheet_search._cuda', return_value=np.zeros((4, 3), dtype=np.int64)):
            with self.assertRaises(AssertionError):
                solver.search(t, x, y, torch=object(), verify=True)

    def test_gpu_matches_cpu_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Optional PyTorch installation absent')
        if not torch.cuda.is_available():
            self.skipTest('No CUDA device')
        t, x, y = examples(solver.CHUNK + 1)
        t[0] = 4
        t[1:4] %= 4
        solver.search(t, x, y, torch=torch, verify=True)


if __name__ == '__main__':
    unittest.main()
