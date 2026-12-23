"""Independent checks of warning-world timing, matching and hidden interventions."""
import unittest

import numpy as np

import revisit_world
from warning_world import TRAIN, TEST, make


class WarningWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed, cls.n, cls.steps = 2347, 96, 300
        cls.data = {name: make(cls.seed, cls.n, cls.steps, name) for name in TEST}

    def test_conditions_and_original_replays(self):
        self.assertEqual(TRAIN, ('stable', 'swap', 'lag', 'parity'))
        self.assertEqual(TEST, TRAIN + ('silent', 'opposite', 'stuck',
                                        'shared_feedback', 'all_shared'))
        for name in revisit_world.CONDITIONS:
            expected = revisit_world.make(self.seed, self.n, self.steps, name)
            self.assertEqual(self.data[name].keys(), expected.keys())
            for field in expected:
                np.testing.assert_array_equal(self.data[name][field], expected[field])
        with self.assertRaises(ValueError):
            make(self.seed, condition='unlisted')

    def test_only_old_best_device_can_change_after_switch(self):
        swap = self.data['swap']
        old = self.data['stable']['best']
        changed = (old[:, :, None] == np.arange(3))
        changed &= np.arange(self.steps)[None, :, None] >= swap['switch'][:, None, None]
        for name in ('lag', 'parity', 'opposite', 'stuck'):
            w = self.data[name]
            self.assertEqual(w.keys(), swap.keys())
            for key in swap.keys() - {'reports'}:
                np.testing.assert_array_equal(w[key], swap[key])
            np.testing.assert_array_equal(w['reports'][~changed], swap['reports'][~changed])
            self.assertEqual(w['reports'].dtype, np.int8)
            self.assertTrue(np.isin(w['reports'], [0, 1]).all())

    def test_exact_lag_parity_opposite_and_stuck_bits(self):
        w = self.data['swap']
        rng = np.random.default_rng([89011, self.seed, 6])
        noise = rng.integers(10, size=w['reports'].shape, dtype=np.int8) == 0
        fixed = np.random.default_rng([89021, self.seed]).integers(
            2, size=self.n, dtype=np.int8)
        self.assertEqual(set(fixed), {0, 1})
        for row, time in enumerate(w['switch']):
            device = w['best'][row, 0]
            err = noise[row, time:, device]
            current = w['primary'][row, time:]
            previous = w['primary'][row, time-1:-1]
            expected = {'lag': previous ^ err,
                        'parity': (current ^ previous) ^ err,
                        'opposite': (1 - current) ^ err,
                        'stuck': fixed[row]}
            for name, bits in expected.items():
                np.testing.assert_array_equal(self.data[name]['reports'][row, time:, device], bits)

    def test_fresh_arrays_and_minimum_length(self):
        for name in ('lag', 'parity', 'opposite', 'stuck'):
            a = make(23, 4, 3, name)
            b = make(23, 4, 3, name)
            np.testing.assert_array_equal(a['switch'], 1)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
                self.assertFalse(np.shares_memory(a[key], b[key]))
            a['prior'].fill(-1)
            a['reports'].fill(-1)
            c = make(23, 4, 3, name)
            np.testing.assert_array_equal(c['prior'], b['prior'])
            np.testing.assert_array_equal(c['reports'], b['reports'])


if __name__ == '__main__':
    unittest.main()
