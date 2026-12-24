"""Checks on tiny fixtures. No reserved 103 boards."""
import unittest
from unittest.mock import patch

import numpy as np

import scope_range as r


class JumpRange(unittest.TestCase):
    def test_all_offsets_fit_and_lengths_change_support(self):
        for stride in r.STRIDES:
            for k in r.LENGTHS:
                required = r.jump._oracle((*stride, k))
                self.assertEqual(len(set(required)), 2*k+2)
                self.assertTrue(all(0 <= j <= r.grid.CMD for j in required))

    def test_worlds_matched_and_stream_has_no_resets(self):
        v, board, seq, held, cmds = r._draw(18, 1)
        self.assertEqual(held.shape, (2, 80, 80))
        np.testing.assert_equal(held[0], held[1])
        np.testing.assert_equal(seq[::2], 1-seq[1::2])
        np.testing.assert_equal(cmds[:, 0], 1-cmds[:, 1])
        for length in r.LENGTHS:
            x, y = r._stream(board, seq[:4], (*v, length))
            np.testing.assert_equal(x[4096:, r.grid.MIDDLE], y[:-4096])
            np.testing.assert_equal(x[::4096, r.grid.CMD], seq[:4])

    def test_cache_matches_graph(self):
        v, board, seq, held, cmds = r._draw(71, 2)
        x, y = r._stream(board, seq[:2], (*v, 2))
        models = [r.fit(x, y, 30, first=True), r.fit(x, y, 30, first=False),
                  (1, np.empty((0, 4), '<u2'))]
        for rule in models:
            cache, f = r._compile(rule)
            a = r.graph.forecast(cache, held, cmds[:3], f)
            b = r.graph.forecast(rule, held, cmds[:3], r.graph.step)
            np.testing.assert_equal(a, b)

    def test_equal_first_eight_and_no_reference_in_lock(self):
        v, board, seq, held, cmds = r._draw(91, 0)
        x, y = r._stream(board, seq, (*v, 1))
        fixed = (3, np.array([[r.grid.CMD, 0, 1, 2]], dtype='<u2'))
        with patch.object(r.jump, '_target', side_effect=AssertionError), \
             patch.object(r, 'fit', return_value=fixed) as mocked:
            paths, models = r._lock(x, y, 91, held, cmds[:3])
        self.assertEqual(set(models), set(r.METHODS))
        for call, (name, budget) in zip(mocked.call_args_list, r.METHODS.items(), strict=True):
            self.assertEqual(call.kwargs['first'], name != 'greedy8')
            np.testing.assert_equal(call.args[0], x[:4096*budget])
            np.testing.assert_equal(call.args[1], y[:4096*budget])
            self.assertFalse(paths[name].flags.writeable)

    def test_per_world_paired_scores(self):
        def entry(wrong):
            return dict(errors=[wrong, wrong], hit=1300, union=1300,
                        nbytes=10, addresses=[r.grid.CMD])
        cases = [dict(models={k:entry(int(k=='greedy8' and j==3)) for k in r.METHODS},
                      active=1300, first_active=1000) for j in r.LENGTHS]
        rows = [dict(cases=cases, stride=[1, 1]) for _ in range(3)]
        stats = r._stats(rows)
        self.assertAlmostEqual(stats['paired']['exact']['greedy8']['gain'], 1/3)
        cases[0]['models']['first2']['hit'] = 1400
        with self.assertRaises(ValueError):
            r._stats(rows)
