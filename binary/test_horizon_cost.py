"""068. Repeated fits and predictions, median cost and report checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import horizon_cost as cost


class HorizonCost(unittest.TestCase):
    def test_rotation_and_repeatability(self):
        calls = []

        def run(i):
            calls.append(i)
            return i.encode()

        jobs = {k: lambda k=k: run(k) for k in 'abcde'}
        with patch.object(cost, 'perf_counter_ns', side_effect=range(70)):
            warm, stats = cost.measure_calls(jobs, bytes)
        self.assertEqual(''.join(calls), 'abcde'+'abcde'+'bcdea'+'cdeab'+'deabc'+'eabcd'
                         +'abcde'+'bcdea')
        self.assertEqual(warm['a'], b'a')
        self.assertEqual(stats['c']['times_ns'], [1]*7)
        self.assertEqual(stats['c']['median_ms'], 1e-6)
        self.assertNotEqual(stats['d']['digest'], stats['a']['digest'])
        with self.assertRaisesRegex(ValueError, 'changed output'):
            cost.measure_calls({'drift': iter([b'a', b'b']).__next__}, bytes)

    def test_crossover_and_no_savings(self):
        def times(c, p):
            return dict(compact=dict(times_ns=[c, c, 99999]), packed=dict(times_ns=[p]*3))
        self.assertEqual(cost.crossover(times(11, 1), times(2, 5)), 4)
        self.assertEqual(cost.crossover(times(11, 1), times(2, 4)), 5)
        self.assertEqual(cost.crossover(times(1, 1), times(2, 2)), 0)
        self.assertEqual(cost.crossover(times(1, 2), times(2, 3)), 0)
        self.assertIsNone(cost.crossover(times(2, 1), times(2, 2)))
        self.assertIsNone(cost.crossover(times(1, 2), times(3, 2)))

    def test_real_models_and_exclusive_report(self):
        rng = np.random.default_rng(cost.BASE)
        x = rng.integers(-800, 801, (64, 16), dtype=np.int32)
        delta = rng.integers(-100, 101, (64, 4), dtype=np.int16)
        compact = cost.rule_memory.fit(x, delta, bins=32, current=True)
        packed = cost.rollout_memory.fit(x, delta)
        self.assertEqual(cost.storage(compact)['array_bytes'], 1536)
        self.assertEqual(cost.storage(packed)['array_bytes'], 64*(14+8)+16*7*4)
        with TemporaryDirectory() as tmp, patch.object(cost, 'RUNS', Path(tmp).resolve()):
            folder = cost.RUNS/'068-demo'
            folder.mkdir()
            obj = cost.storage(compact)
            with self.assertRaises(ValueError):
                cost.save(cost.RUNS, obj)
            with self.assertRaises(ValueError):
                cost.save(folder, {'x': 'x'*(12*1024)})
            cost.save(folder, obj)
            with self.assertRaises(FileExistsError):
                cost.save(folder, obj)
            self.assertEqual(json.loads((folder/'cost.json').read_text()), obj)


if __name__ == '__main__':
    unittest.main()
