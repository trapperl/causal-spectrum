"""Regression checks for offline inspection of a locked decision."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

import spectrum_plan
import spectrum_trace as trace


class Diagnostic(TestCase):
    def test_development_cut(self):
        data, timing = trace.development()
        self.assertEqual((data['measured_boards'], data['transfer_boards']), (8, 5))
        self.assertEqual((data['expanded'], data['projected']), (926, 12_096))
        self.assertFalse(data.keys() & timing.keys())
        self.assertEqual(data['first_board_loss'], 5)
        cut = data['levels'][4]
        self.assertEqual((cut['rank'], cut['score'], cut['cutoff']), (23, 21_735, 21_674))
        self.assertEqual((cut['kept'], cut['merged'], cut['witness_word']), (16, 0, 'discarded'))
        self.assertTrue(all(r['witness_board'] == 'absent' for r in data['levels'][5:]))

    def test_equal_board_survives_dropped_word(self):
        links = np.zeros((24, 24, 2), bool)
        board = np.ones((24, 24), bool)
        result = spectrum_plan.plan(links, board, board, 3, 1)
        args = links, board, board, 1
        data = trace.replay(*args, result, (1, 1, 1))
        self.assertIsNone(data['first_board_loss'])
        self.assertEqual(data['projected'], 0)
        self.assertEqual([r['witness_word'] for r in data['levels']], ['merged', 'absent', 'absent'])
        self.assertTrue(all(r['witness_board'] == 'kept' for r in data['levels']))
        with self.assertRaises(ValueError):
            trace.replay(*args, replace(result, expanded=123), (1, 1, 1))
        with self.assertRaises(ValueError):
            trace.replay(*args, result, (1, 1))
