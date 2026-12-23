"""067. Check alternating timing, model sizes and exclusive report creation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import rule_cost as cost


class RuleCost(unittest.TestCase):
    def test_matched_rollouts_and_alternating_order(self):
        query = np.zeros((1, 16), dtype=np.int32)
        plans = np.ones((1, 8), dtype=np.uint8)
        calls = []

        def model(i):
            def rollout(x, actions):
                self.assertIs(x, query)
                self.assertIs(actions, plans)
                calls.append(i)
                return np.full((1, 8, 4), i, dtype=np.int64)
            return SimpleNamespace(rollout=rollout)

        models = {'rules': model(0), 'packed': model(1)}
        with patch.object(cost, 'perf_counter_ns', side_effect=range(28)):
            result = cost.latency(models, query, plans)
        self.assertEqual(calls, [0, 1]+[0, 1, 1, 0]*3+[0, 1])
        self.assertEqual(result['rules']['times_ns'], [1]*7)
        self.assertEqual(result['packed']['median_ms'], 1e-6)
        self.assertNotEqual(result['rules']['state_digest'], result['packed']['state_digest'])
        with self.assertRaises(AssertionError):
            cost.latency({'drift': SimpleNamespace(rollout=lambda *_: np.array([calls.pop()]))},
                         query, plans)

    def test_storage_and_output_limits(self):
        model = SimpleNamespace(export=lambda: {'label': [3, 4]})
        result = cost.storage(model, dict(a=np.zeros((4, 2), dtype=np.int16)))
        self.assertEqual(result['array_bytes'], 16)
        self.assertEqual(result['compact_json_bytes'], len('{"label":[3,4]}'))
        with TemporaryDirectory() as tmp, patch.object(cost, 'RUNS', Path(tmp).resolve()):
            folder = cost.RUNS/'067-demo'
            folder.mkdir()
            with self.assertRaises(ValueError):
                cost.save(cost.RUNS, result)
            with self.assertRaises(ValueError):
                cost.save(folder, {'x': 'x'*8192})
            cost.save(folder, result)
            with self.assertRaises(FileExistsError):
                cost.save(folder, {})
            self.assertEqual(json.loads((folder/'cost.json').read_text()), result)


if __name__ == '__main__':
    unittest.main()
