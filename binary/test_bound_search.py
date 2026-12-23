"""Adversarial and scalar checks for the two-tier search."""
from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

import bound_search as s


def scalar(table, old, demos, values, available, order, oracle, directed):
    seen = dict(zip(demos, values))
    open_rows = set(np.flatnonzero(available)) - set(seen)
    picks, stats, splits = [], [], []
    for j in range(9):
        errors = [sum(behavior[i] != value for i, value in seen.items()) for behavior in table]
        tiers = []
        for offset, local in [(0, errors[:old]), (old, errors[old:])]:
            best = min(local)
            gap = sorted(local)[1]-best if len(local) > 1 else 25
            tiers.append([local.index(best)+offset, best, local.count(best), gap])
        stats.append(tiers)
        top = [f for f, e in zip(table, errors) if e == min(errors)]
        pairs = {i:sum(a[i] != b[i] for a, b in combinations(top, 2)) for i in open_rows}
        splits.append(int(any(pairs.values())))
        if j < 8:
            k = max(open_rows, key=lambda i:(pairs[i] if directed else 0, order[i]))
            picks.append(k)
            seen[k] = oracle[j][k]
            open_rows.remove(k)
    return stats, picks, splits


def examples(n=5, size=43):
    rng = np.random.default_rng(8031)
    table = rng.integers(4, size=(size, 64), dtype=np.uint8)
    extra = rng.integers(4, size=(8, n, 64), dtype=np.uint8)
    demo = rng.permuted(np.tile(np.arange(64), (n, 1)), axis=1)[:, :16]
    priority = rng.permuted(np.tile(np.arange(64), (n, 1)), axis=1)
    values = rng.integers(4, size=demo.shape, dtype=np.uint8)
    allowed = np.ones((n,64), bool)
    allowed[:, 20:37] = False
    return (table, size//2, demo, values, allowed, priority), extra


class BoundSearchTests(unittest.TestCase):
    def test_trace_against_literal_pairs_and_all_evidence(self):
        args, oracle = examples()
        table, old, demo, v, mask, order = args
        table[:, :16] = 0
        demo[0] = np.arange(16)
        v[0] = 0
        saved = mask.copy()
        for directed in (False, True):
            calls = []
            def ask(step, rows):
                self.assertEqual(step, len(calls))
                self.assertEqual(rows.dtype, np.int64)
                calls.append(rows.copy())
                return oracle[step, np.arange(len(rows)), rows]

            result = s.trace(*args, ask, directed=directed, return_split=True)
            self.assertEqual(len(calls), 8)
            np.testing.assert_array_equal(mask, saved)
            np.testing.assert_array_equal(result[1], np.stack(calls, axis=1))
            for i in range(len(v)):
                expected = scalar(table.tolist(), old, demo[i].tolist(), v[i].tolist(),
                                  mask[i], order[i], oracle[:, i].tolist(), directed)
                for a, b in zip(result, expected):
                    self.assertEqual(a.dtype, np.int64)
                    np.testing.assert_array_equal(a[i], b)

    def test_only_accessible_rows_can_distinguish(self):
        args, _ = examples(1,2)
        t, _, d, v, mask, order = args
        t.fill(0)
        t[1, 24] = 1
        d[0] = np.arange(16)
        v.fill(0)
        order[0] = np.arange(64)
        def zeros(step, key):
            return np.zeros_like(key)

        stats, picks, split = s.trace(*args, zeros, return_split=True)
        self.assertFalse(split.any())
        np.testing.assert_array_equal(picks[0], np.arange(63,55,-1))
        self.assertTrue((stats[..., 3] == 25).all())
        mask[0, 24] = True
        stats, picks, split = s.trace(*args, zeros, return_split=True)
        np.testing.assert_array_equal(split[0], [1]+[0]*8)
        self.assertEqual(picks[0, 0], 24)
        np.testing.assert_array_equal(stats[0, 1], [[0,0,1,25],[1,1,1,25]])
        random = s.trace(*args, zeros, directed=False, return_split=True)
        self.assertTrue(random[2].all())
        self.assertEqual(len(s.trace(*args, zeros)), 2)

    def test_gap_and_first_winner_under_ties(self):
        args, _ = examples(1,5)
        t, _, d, v, mask, order = args
        t.fill(0)
        t[1, 16] = 1
        t[2:, :4] = 2
        t[3, 17] = 2
        t[4, 18] = 3
        d[0] = np.arange(16)
        v.fill(0)
        order[0] = np.arange(64)
        stats, picks = s.trace(*args, lambda step,k:np.zeros_like(k))
        np.testing.assert_array_equal(stats[0, 0], [[0,0,2,0],[2,4,3,0]])
        self.assertEqual(picks[0, 0], 16)
        np.testing.assert_array_equal(stats[0, 1], [[0,0,1,1],[2,4,3,0]])

    def test_bad_inputs_and_parity_failure(self):
        args, answers = examples(1)
        t, old, d, v, mask, order = args
        for i, bad in [(0,t+4),(1,len(t)),(2,0*d),(3,4+v),(4,~mask & False),
                       (5,order+1),(5,order*0)]:
            inputs = list(args)
            inputs[i] = bad
            with self.assertRaises(ValueError):
                s.trace(*inputs, lambda *_:self.fail('Observation requested too early'))
        with self.assertRaises(ValueError):
            s.trace(*args, lambda step,k:np.full_like(k,4))

        observed = []
        def ask(step, key):
            observed.append(step)
            return answers[step, [0], key]

        def fake(inputs, query, directed, torch, guard):
            stats, picks, splits = s._cpu(inputs, query, directed, guard)
            splits[0,-1] ^= 1
            return stats, picks, splits
        with patch('bound_search._cuda', side_effect=fake), self.assertRaises(AssertionError):
            s.trace(*args, ask, torch=object(), verify=True)
        self.assertEqual(observed, list(range(8)))

    def test_cuda_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Optional PyTorch installation absent')
        if not torch.cuda.is_available():
            self.skipTest('No CUDA device')
        args, answers = examples(s.CHUNK+1, 89)
        args[0][:,:16] = 0
        args[2][:3] = np.arange(16)
        for directed in (False, True):
            count = []
            def ask(step, key):
                count.append(step)
                return answers[step, np.arange(len(key)), key]
            s.trace(*args, ask, directed=directed, torch=torch, verify=True, return_split=True)
            self.assertEqual(count, list(range(8)))


if __name__ == '__main__':
    unittest.main()
