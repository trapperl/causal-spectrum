"""Check all three smoke budgets and exact GPU costs on small samples."""
import json
import unittest

import numpy as np

from batch_experiment import Ranker
import carry_cost
from carry_experiment import SUITE
import carry_hidden as hidden
import free_plan


class CarrySuiteTest(unittest.TestCase):
    def test_exact_matching_implementations(self):
        base = 15_019_891
        lib = hidden.bank(base, size=64)
        truth = hidden.targets(base, 16)
        data = [hidden.observe(base, truth, np.full(16, j)) for j in hidden.FIXED]
        modes, linear = carry_cost.matchers(lib, 16)
        expected = modes['current'](data)
        for name in ('packed_cpu', 'signed_matmul'):
            np.testing.assert_array_equal(modes[name](data), expected)
        words = carry_cost.pack(lib.binary)
        delta = words ^ words[::-1]
        np.testing.assert_array_equal(carry_cost.pop48(delta), np.bitwise_count(delta))
        self.assertEqual(carry_cost.pop48((1 << 48)-1), 48)
        pred = linear(data)
        self.assertEqual(pred.shape, truth.shape)
        self.assertTrue(((pred >= hidden.LOW) & (pred <= hidden.HIGH)).all())
        with self.assertRaises(ValueError):
            carry_cost.pack(lib.binary[:, :, :47])

    def test_budget_and_seed_separation(self):
        refs = json.loads(SUITE.reference.read_text())
        self.assertEqual(set(refs), set(SUITE.studies))
        used = set()
        for s, count in zip(SUITE.studies, (1033360, 534288, 1124112), strict=True):
            self.assertEqual(refs[s], SUITE.truth(s))
            self.assertEqual(count, refs[s]['comparisons'])
            full = SUITE.settings(s, 'overnight')
            pilot = SUITE.settings(s, 'pilot')
            self.assertEqual((full['blocks'], pilot['blocks']), (16, 2))
            self.assertEqual(full['machines'], 16 if s == '061' else 128)
            self.assertEqual(full['smoke_base'], pilot['smoke_base'])
            bases = [full['smoke_base']]
            for run in (pilot, full):
                bases.append(run['timing_base'])
                bases.extend(run['base']+run['stride']*i for i in range(run['blocks']))
            for base in bases:
                for j in range(4 if s == '061' else 1):
                    self.assertNotIn(base+j, used)
                    used.add(base+j)

    def test_cuda_distances_and_torque(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        base = 15_020_084
        gpu, cpu = Ranker(torch, True), Ranker()
        lib = hidden.bank(base, size=64)
        ids = np.arange(16)
        obs = hidden.observe(base, hidden.targets(base, 16), ids)
        for mode in ('binary', 'continuous'):
            np.testing.assert_array_equal(hidden.distances(lib, ids, obs, gpu, mode),
                                          hidden.distances(lib, ids, obs, cpu, mode))
        grid = np.broadcast_to(free_plan.TORQUES[None, :, None], (16, 41, 1))
        targets = np.linspace(-5., 5., 16)[:, None]
        np.testing.assert_array_equal(gpu(grid, targets), cpu(grid, targets))
        self.assertEqual(gpu.count, 16*(64*2+41))


if __name__ == '__main__':
    unittest.main()
