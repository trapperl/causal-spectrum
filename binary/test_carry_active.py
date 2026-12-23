"""063. Check the information boundary, action costs and matched controls."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import carry_active as active
import carry_hidden as hidden
from inquiry_run import check_model


BASE = 15_020_081


class ProbeSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = hidden.bank(BASE, size=64)
        cls.truth = hidden.targets(BASE, 16)

    def test_select_discriminating_pulse_and_exclude_used(self):
        # Only pulse 9 distinguishes the two groups. Constant bits cannot.
        bits = np.zeros_like(self.lib.binary)
        bits[9, ::2, :] = 1
        labels = np.where(np.arange(64)[:, None] % 2, hidden.LOW, hidden.HIGH)
        lib = replace(self.lib, binary=bits, labels=labels)
        used = np.zeros((2, len(bits)), bool)
        used[:, 0] = True
        used[1, 9] = True
        with patch.object(hidden.plant, 'step', side_effect=AssertionError('Peek')):
            ids = active.choose(lib, np.zeros((2, 64), int), used)
        np.testing.assert_array_equal(ids, [9, 1])
        with self.assertRaises(ValueError):
            active.choose(lib, np.zeros((2, 64), int), ~np.zeros_like(used))

    def test_schedules_are_paired_and_row_local(self):
        def measure(ids):
            return hidden.observe(BASE, self.truth, ids)

        order, pred = active.infer(self.lib, BASE, 16, measure, Ranker(), lambda: None)
        for name, action in order.items():
            np.testing.assert_array_equal(action[:, 0], hidden.FIXED[0])
            self.assertTrue(np.all(np.diff(np.sort(action, axis=1), axis=1) > 0))
            self.assertTrue(((action >= 0) & (action < len(hidden.PULSES))).all())
        np.testing.assert_array_equal(order['yoked'], np.roll(order['active'], 1, axis=0))
        np.testing.assert_array_equal(order['fixed'], order['continuous'])
        np.testing.assert_array_equal(order['random'], active.schedule(BASE, 16, 'random'))
        # Alter another target's measurements. Only it and its yoked partner can change.
        def edited(ids):
            data = measure(ids)
            data[0] = data[3]
            return data
        other, forecast = active.infer(self.lib, BASE, 16, edited, Ranker(), lambda: None)
        np.testing.assert_array_equal(order['active'][1:], other['active'][1:])
        for key in pred:
            np.testing.assert_array_equal(pred[key][2:], forecast[key][2:])

    def test_no_retrospective_selection_or_scoring(self):
        events = []
        def observe(base, truth, ids):
            events.append(ids.copy())
            return original(base, truth, ids)
        def grade(truth, pred):
            self.assertEqual(len(events), 1+len(active.METHODS)*3)
            return original_metrics(truth, pred)
        original, original_metrics = hidden.observe, hidden.metrics
        rank = Ranker()
        with (patch.object(hidden, 'BANK', 64), patch.object(hidden, 'bank', return_value=self.lib),
              patch.object(hidden, 'observe', side_effect=observe),
              patch.object(hidden, 'metrics', side_effect=grade)):
            scores, model = active.run('063', BASE, 16, rank, lambda: None)
            self.assertEqual(rank.count, 16*active.comparisons('063'))
        check_model(model)
        for i, method in enumerate(active.METHODS):
            scheduled = np.array(model['schedules'][method])
            seen = np.column_stack([events[0], *events[1+3*i:4+3*i]])
            np.testing.assert_array_equal(scheduled, seen)
        for group, methods in active.GROUPS['063'].items():
            for method in methods:
                bits = model['outcomes'][group][method]
                self.assertEqual(scores[group][method], dict(correct=bits.count('1'), n=16))
        for key in ('all', 'forecast'):
            row = model['outcomes'][key+'_budget']
            self.assertEqual(row['active2'], model['outcomes']['two_'+key]['active'])
            self.assertEqual(row['fixed4'], model['outcomes']['four_'+key]['fixed'])


if __name__ == '__main__':
    unittest.main()
