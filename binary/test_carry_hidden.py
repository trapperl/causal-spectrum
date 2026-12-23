"""062. Exercise the measurement boundary, paired noise and exact rankings."""
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
import carry_hidden as h
from inquiry_run import check_model


BASE = 15010002


class HiddenProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = h.bank(BASE, size=64)
        cls.truth = h.targets(BASE, 32)

    def test_programs_have_equal_cost_and_hide_a_separate_action(self):
        self.assertEqual(h.PULSES.shape, (16, h.STEPS))
        np.testing.assert_array_equal(abs(h.PULSES), 1.5)
        np.testing.assert_array_equal(h.PULSES.sum(1), 0.)
        self.assertEqual(len(np.unique(h.PULSES*h.PULSES[:, :1], axis=0)), 16)
        self.assertEqual(len(set(h.FIXED)), 4)
        self.assertEqual(h.HELD_OUT.shape, (h.STEPS,))
        self.assertFalse((h.PULSES == h.HELD_OUT).all(1).any())

    def test_train_and_target_separate_and_thresholds_train_only(self):
        y = np.vstack((self.lib.labels, self.truth))
        self.assertEqual(len(np.unique(y, axis=0)), len(y))
        self.assertTrue(((y >= h.LOW) & (y < h.HIGH)).all())
        np.testing.assert_array_equal(self.lib.binary, self.lib.continuous >= 0)
        np.testing.assert_array_equal(self.lib.binary.sum(1), len(self.lib.labels)//2)
        np.testing.assert_allclose(self.lib.continuous.std(1), 1.)
        ids = np.arange(len(self.truth)) % len(h.PULSES)
        obs = h.observe(BASE, self.truth, ids)
        expected = obs[:, 3::4].reshape(len(ids), -1)-self.lib.center[ids]
        np.testing.assert_array_equal(h.encoded(self.lib, ids, obs, 'binary'), expected >= 0)
        np.testing.assert_allclose(h.encoded(self.lib, ids, obs, 'continuous'),
                                   expected/self.lib.scale[ids])

    def test_noise_follows_target_and_action(self):
        ids = np.arange(len(self.truth)) % len(h.PULSES)
        varied = h.observe(BASE, self.truth, ids)
        shared = h.observe(BASE, self.truth, np.full(len(ids), 2))
        np.testing.assert_array_equal(varied[ids == 2], shared[ids == 2])
        self.assertFalse(np.array_equal(varied, h.observe(BASE+1, self.truth, ids)))
        for bad in (ids[:-1], ids+1, ids-1, ids.astype(float)):
            with self.assertRaises(ValueError):
                h.observe(BASE, self.truth, bad)

    def test_binary_distance_is_hamming_and_estimator_cannot_simulate(self):
        ids = np.arange(len(self.truth)) % len(h.PULSES)
        obs = h.observe(BASE, self.truth, ids)
        rank = Ranker()
        with patch.object(h.plant, 'step', side_effect=AssertionError('Simulator queried')):
            d = h.distances(self.lib, ids, obs, rank, 'binary')
            q = h.encoded(self.lib, ids, obs, 'binary')
            raw = np.count_nonzero(self.lib.binary[ids] != q[:, None], axis=2)
            np.testing.assert_array_equal(d, raw*4096**2)
            self.assertEqual(rank.count, len(ids)*len(self.lib.labels))
            pred = h.estimate(self.lib.labels, d)
            self.assertTrue(((pred >= h.LOW) & (pred <= h.HIGH)).all())
            ties = h.estimate(self.lib.labels, np.zeros_like(d[:1]))
            np.testing.assert_allclose(ties[0], self.lib.labels[:h.NEIGHBORS].mean(0))
            with self.assertRaises(ValueError):
                h.distances(self.lib, ids, obs, rank, 'wrong')

    def test_physical_errors_and_unseen_response(self):
        perfect = h.metrics(self.truth, self.truth)
        self.assertEqual(tuple(perfect), h.METRICS)
        self.assertTrue(all(row.all() for row in perfect.values()))
        wrong = self.truth.copy()
        wrong[:, 0] = np.where(wrong[:, 0] > .4, h.LOW[0], h.HIGH[0])
        scored = h.metrics(self.truth, wrong)
        self.assertFalse(scored['all'].any())
        self.assertFalse(scored['upper'].any())
        self.assertTrue(scored['lower'].all())
        self.assertFalse(scored['forecast'].all())

    def test_budget_and_evidence(self):
        calls = []
        def record(base, truth, ids):
            calls.append(ids.tolist())
            return _observe(base, truth, ids)

        _observe = h.observe
        rank = Ranker()
        with (patch.object(h, 'bank', return_value=self.lib),
              patch.object(h, 'BANK', len(self.lib.labels)),
              patch.object(h, 'observe', side_effect=record)):
            totals, model = h.run('062', BASE, 16, rank, lambda: None)
            self.assertEqual(rank.count, 16*h.comparisons('062'))
        self.assertEqual(calls, [[p]*16 for p in h.FIXED])
        self.assertEqual(h.comparisons('062'), 32768)
        check_model(model)
        self.assertEqual(set(totals), set(h.GROUPS['062']))
        for key in ('all', 'forecast'):
            result = model['outcomes']
            self.assertEqual(result['budget_'+key]['four'], result[key]['binary'])
            self.assertEqual(result['budget_'+key]['one'], result['one_'+key]['binary'])
        for group, methods in h.GROUPS['062'].items():
            for name in methods:
                bits = model['outcomes'][group][name]
                self.assertEqual(len(bits), 16)
                self.assertEqual(totals[group][name], dict(correct=bits.count('1'), n=16))


if __name__ == '__main__':
    unittest.main()
