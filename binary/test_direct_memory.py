"""064. Integer-only predictions, matched branches and a strict information boundary."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import direct_control as ex
from direct_audit import outcomes
from direct_experiment import SUITE
import direct_memory as mem
from inquiry_run import check_model


BASE = 15_101_301


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(BASE)
        cls.x = rng.integers(-3000, 3001, (128, 16), dtype=np.int32)
        cls.y = rng.integers(0, 2, (128, 2, 2)).astype(bool)

    def test_integer_order_thresholds_and_hamming(self):
        for cuts in (1, 7):
            bank = mem.fit(self.x, self.y, cuts)
            ix = np.arange(1, cuts+1)*128//(cuts+1)
            np.testing.assert_array_equal(bank.thresholds, np.sort(self.x, axis=0)[ix].T)
            raw = (self.x[:, :, None] >= bank.thresholds).reshape(len(self.x), -1)
            expected = (raw[:16, None] != raw[None]).sum(2)
            rank = Ranker()
            with patch.object(Ranker, '__call__', side_effect=AssertionError('float quantizer')):
                costs = mem.distance(bank, self.x[:16], rank)
            self.assertEqual(rank.count, 16*128)
            np.testing.assert_array_equal(costs, expected)
            self.assertEqual(bank.keys.nbytes, len(self.x)*2*cuts)
            self.assertEqual(costs.dtype.kind, 'i')
            with self.assertRaises(ValueError):
                bank.predict(self.x.astype(float))
        with self.assertRaises(ValueError):
            mem.fit(self.x, self.y.astype(float))

    def test_actions_and_odd_majority(self):
        x = np.zeros_like(self.x)
        y = np.zeros_like(self.y)
        y[:8, :, 0] = True
        y[:7, :, 1] = True
        y[64:, :, 1] = True
        pred = mem.fit(x, y).predict(x[:2])
        self.assertEqual(pred.shape, (2, 2, 2, 2))
        self.assertTrue((pred[:, :, 0, 0] & pred[:, :, 1, 1]).all())
        self.assertFalse((pred[:, :, 0, 1] | pred[:, :, 1, 0]).any())
        np.testing.assert_array_equal(mem.fit(x, np.roll(y, 64, axis=0)).predict(x[:2]),
                                      pred[:, :, ::-1])

    def test_roundtrip_without_simulation(self):
        bank = mem.fit(self.x, self.y)
        obj = json.loads(json.dumps(bank.export()))
        with patch.object(ex.plant, 'step', side_effect=AssertionError('Used equations')):
            reloaded = mem.Memory.restore(obj)
            np.testing.assert_array_equal(reloaded.predict(self.x), bank.predict(self.x))
            np.testing.assert_array_equal(reloaded.labels, self.y)
        for key, val in [('keys', ''), ('labels', ''), ('k', 14), ('thresholds', [[0.]])]:
            with self.assertRaises(ValueError):
                mem.Memory.restore({**obj, key: val})

    def test_no_outcome_queries_until_commitment(self):
        original_outcomes, original_forecast = ex.outcomes, ex.forecast
        calls, branches = [], []
        def record(base, state, last, commands, part):
            calls.append(part)
            if part == 64005:
                branches.append((state[1].copy(), commands))
            return original_outcomes(base, state, last, commands, part)
        def forecast(*args):
            calls.append('forecast')
            with patch.object(ex.plant, 'step', side_effect=AssertionError('Peek')):
                return original_forecast(*args)
        trace = {}
        with (patch.object(ex, 'outcomes', side_effect=record),
              patch.object(ex, 'forecast', side_effect=forecast)):
            d = SUITE.block('064', BASE, 16, trace=trace)
        self.assertEqual(calls, [64002, 'forecast', 64005, 64005])
        np.testing.assert_array_equal(branches[0][0], branches[1][0])
        self.assertEqual(tuple(c[1] for c in branches), ex.ACTIONS)
        self.assertEqual(d['comparisons'], 141072)
        self.assertEqual(len(d['scores']), 56)
        m = d['model']
        check_model(m)
        self.assertEqual(m['outcomes'], outcomes(m, 16))
        self.assertEqual(ex.encode(mem.Memory.restore(m['memory']).predict(trace['queries'])),
                         m['predictions']['packed'])

    def test_changed_target_future_cannot_change_any_prediction(self):
        original = ex.outcomes
        def reverse(base, state, last, commands, part):
            bits = original(base, state, last, commands, part)
            return ~bits if part == 64005 else bits
        m = SUITE.block('064', BASE+1, 16)['model']
        with patch.object(ex, 'outcomes', side_effect=reverse):
            other = SUITE.block('064', BASE+1, 16)['model']
        self.assertNotEqual(m['observed'], other['observed'])
        self.assertEqual(m['predictions'], other['predictions'])
        self.assertEqual(m['memory'], other['memory'])

    def test_fixture_and_profiles(self):
        self.assertEqual(json.loads(SUITE.reference.read_text()), {'064': SUITE.truth('064')})
        cfg = SUITE.settings('064', 'overnight')
        self.assertEqual((cfg['base'],cfg['machines'],cfg['blocks']), (16300000,128,16))
        self.assertEqual(SUITE.costs('064')*128, 1128576)

    def test_packed_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rank = Ranker(torch, True)
        for cuts in (1, 7):
            bank = mem.fit(self.x, self.y, cuts)
            np.testing.assert_array_equal(bank.predict(self.x[:16], rank), bank.predict(self.x[:16]))
        self.assertEqual(rank.count, 2*128*16)


if __name__ == '__main__':
    unittest.main()
