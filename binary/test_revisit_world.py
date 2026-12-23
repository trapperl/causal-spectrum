"""Check the hidden intervention, matched panels and replay of stored memories."""
import json
import unittest

import numpy as np

from discovery_policy import output
from revisit_world import CONDITIONS, make
from reuse_scale import BANK


class RevisitWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {name: make(451, worlds=96, steps=512, condition=name)
                    for name in CONDITIONS}

    def test_individual_memory_replay(self):
        rules = [e['rule'] for e in json.loads(BANK.read_text())['entries'] if len(e['worlds']) >= 2]
        self.assertEqual(len(rules), 49)
        shape = (8, 73)
        out = make(141, *shape)
        ids = np.random.default_rng([89011, 141, 0]).choice(len(rules), size=shape)
        sizes = np.random.default_rng([89011, 141, 1]).integers(8, 29, size=shape, dtype=np.int8)
        rng = np.random.default_rng([89011, 141, 2])
        actions = np.stack([rng.integers(3, size=shape, dtype=np.int8) for _ in range(28)], axis=2)
        for row in np.ndindex(shape):
            expected = output(rules[ids[row]], actions[row][:sizes[row]])
            self.assertEqual(out['prior'][row], expected)

    def test_swap_and_pairing(self):
        base, swap = self.data['stable'], self.data['swap']
        after = np.arange(512) >= base['switch'][:, None]
        self.assertTrue(((base['switch'] >= 512//3) & (base['switch'] < 1024//3)).all())
        for out in self.data.values():
            for key in ('prior', 'primary', 'truth', 'switch'):
                np.testing.assert_array_equal(out[key], base[key])
            np.testing.assert_array_equal(out['primary'], 1 - out['prior'])
            for k, a in out.items():
                if k == 'switch':
                    continue
                self.assertEqual(a.dtype, np.int8)
                self.assertEqual(a.shape, (96, 512, 3) if k in ('reports', 'roles') else (96, 512))
        np.testing.assert_array_equal(np.sort(base['roles'], axis=2),
                                      np.broadcast_to([0, 1, 2], base['roles'].shape))
        self.assertTrue((base['roles'] == base['roles'][:, :1]).all())
        np.testing.assert_array_equal(swap['best'] != base['best'], after)
        np.testing.assert_array_equal(swap['best'], (swap['roles'] == 0).argmax(2))
        moved = after[:, :, None] & (base['roles'] != 2)
        np.testing.assert_array_equal(moved, base['roles'] != swap['roles'])
        expected_diff = moved & (swap['truth'] != swap['primary'])[:, :, None]
        np.testing.assert_array_equal(base['reports'] != swap['reports'], expected_diff)
        np.testing.assert_array_equal(base['feedback'], swap['feedback'])

    def test_silent_swap(self):
        stable, silent = self.data['stable'], self.data['silent']
        after = np.arange(512) >= silent['switch'][:, None]
        np.testing.assert_array_equal(stable['feedback'], silent['feedback'])
        np.testing.assert_array_equal(stable['best'] != silent['best'], after)
        np.testing.assert_array_equal(silent['roles'][after], 2 - stable['roles'][after])
        same = ~after[:, :, None] | (silent['roles'] == 1)
        np.testing.assert_array_equal(silent['reports'][same], stable['reports'][same])
        post = np.take_along_axis(silent['reports'], stable['roles'].argsort(2), axis=2)
        for j in (0, 2):
            old_channel = post[:, :, j][after]
            self.assertAlmostEqual((old_channel == silent['primary'][after]).mean(), .5, delta=.015)
            self.assertAlmostEqual((old_channel == silent['truth'][after]).mean(),
                                   .5 if j == 0 else .9, delta=.015)

    def test_feedback_fault_and_no_independent_device(self):
        swap, shared = self.data['swap'], self.data['shared_feedback']
        for key in set(swap) - {'feedback'}:
            np.testing.assert_array_equal(swap[key], shared[key])
        after = np.arange(512) >= swap['switch'][:, None]
        np.testing.assert_array_equal(swap['feedback'] != shared['feedback'],
                                      after & (swap['truth'] != swap['primary']))
        all_shared = self.data['all_shared']
        np.testing.assert_array_equal(all_shared['roles'], 1)
        np.testing.assert_array_equal(all_shared['best'], -1)
        np.testing.assert_array_equal(all_shared['feedback'], swap['feedback'])
        for device in all_shared['reports'].transpose(2, 0, 1):
            self.assertAlmostEqual((device == all_shared['primary']).mean(), .9, delta=.01)
            self.assertAlmostEqual((device == all_shared['truth']).mean(), .5, delta=.01)

    def test_marginals_and_independent_error_draws(self):
        w = self.data['swap']
        reports = np.take_along_axis(w['reports'], w['roles'].argsort(2), axis=2)
        good, echo, coin = reports.transpose(2, 0, 1)
        self.assertAlmostEqual((w['truth'] == w['prior']).mean(), .5, delta=.01)
        self.assertAlmostEqual((coin == w['truth']).mean(), .5, delta=.01)
        self.assertAlmostEqual((coin == w['primary']).mean(), .5, delta=.01)
        errors = [good != w['truth'], echo != w['primary'], w['feedback'] != w['truth']]
        for i, err in enumerate(errors):
            self.assertAlmostEqual(err.mean(), .1, delta=.01)
            for other in errors[:i]:
                self.assertAlmostEqual((err & other).mean(), .01, delta=.003)

    def test_deterministic_and_isolated(self):
        first = make(41, 5, 32)
        second = make(41, 5, 32)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
            self.assertFalse(np.shares_memory(first[key], second[key]))
        with self.assertRaises(ValueError):
            make(41, condition='unknown')


if __name__ == '__main__':
    unittest.main()
