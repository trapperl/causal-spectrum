"""Regression cases for the public two-budget search."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import spectrum
import spectrum_check as check
from spectrum_plan import Plan


class Widen(TestCase):
    def test_exact_stops_without_retry(self):
        _, model, _ = check._layout(check.demo.SEED, False)
        empty = np.zeros((24, 24), bool)
        answer, = model.widen(empty, empty, 8)
        self.assertTrue(answer.exact)
        self.assertEqual(answer.expanded, model.plan(empty, empty, 8).expanded)

    def test_preserve_initial_answer_on_tie_or_regression(self):
        _, model, _ = check._layout(check.demo.SEED, False)
        board = np.zeros((24, 24), bool)
        first = Plan((0,), board, False, 2, 4)
        for distance in (4, 6):
            second = Plan((1,), board, False, 2, distance)
            with patch.object(spectrum.Snapshot, 'plan', side_effect=[first, second]) as plan:
                answers = model.widen(board, board, 1)
                self.assertIs(next(answers), first)
                self.assertEqual(plan.call_count, 1)
                best, = answers
                self.assertEqual((best.commands, best.expanded, best.distance), ((0,), 4, 4))
                self.assertEqual([call.kwargs['width'] for call in plan.call_args_list], [16, 48])

    def test_reproduce_saved_recovery_with_detached_inputs(self):
        path = Path(__file__).resolve().parents[1]/'results/spectrum/planning.json'
        row = next(r for r in json.loads(path.read_bytes())['rows']
                   if r['plans']['original']['distance'] and not r['plans']['wider']['distance'])
        actual, model, _ = check._layout(row['seed'], False)
        start, witness = check.demo._challenge(row['seed'], 20)
        goal = check.demo._replay(actual, start, witness)[-1]
        answers = model.widen(start, goal, 32)
        first = next(answers)
        self.assertFalse(first.exact)
        start[:] = False
        goal[:] = True
        final, = answers
        self.assertTrue(final.exact)
        saved = row['plans']['wider']
        self.assertEqual(''.join(map(str, final.commands)), saved['commands'])
        self.assertEqual(final.expanded, saved['graph_steps'])
