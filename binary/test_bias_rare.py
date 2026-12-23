"""Check rare exception worlds by direct replay of original transfer tasks."""
from itertools import combinations
import unittest

import numpy as np

from bias_rare import TRAIN, TEST, generate
from discovery_policy import ZERO, output
from reuse_world import target


class RareWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = dict(seed=61, index=3, rule=target('repeat', 61, 3))
        cls.pair = generate(cls.record, 'pair')
        cls.near = generate(cls.record, 'near')

    def test_sequences_and_suffixes(self):
        words = self.pair['words']
        self.assertEqual((TRAIN, TEST), (4096, 2048))
        self.assertEqual(words.shape, (6144, 64))
        self.assertEqual(self.pair['suffixes'].shape, (6144, 8))
        self.assertEqual(words.dtype, np.int8)
        self.assertEqual(len(set(map(bytes, words))), len(words))
        self.assertTrue(np.isin(words, [-1, 0, 1, 2]).all())
        lengths = (words >= 0).sum(axis=1)
        self.assertTrue(np.isin(lengths[:TRAIN], range(12, 31)).all())
        self.assertTrue(np.isin(lengths[TRAIN:], range(40, 65)).all())
        np.testing.assert_array_equal(words == -1, np.arange(64) >= lengths[:, None])
        np.testing.assert_array_equal(self.pair['suffixes'],
                                      [w[w >= 0][::-1][:8] for w in words])

    def test_independent_replay_and_exact_motif(self):
        histories = [row[row >= 0].tolist() for row in self.pair['words']]
        for family, world in [('pair', self.pair), ('near', self.near)]:
            reference = target(family, 61, 3)
            np.testing.assert_array_equal(world['truth'], [output(reference, w)
                                                            for w in histories])
            np.testing.assert_array_equal(world['prior'], [output(self.record['rule'], w)
                                                            for w in histories])
        motif = np.random.default_rng([88602, 61, 3]).integers(3, size=4).tolist()
        trigger = self.near['trigger']
        np.testing.assert_array_equal(trigger, [w[-4:] == motif for w in histories])
        np.testing.assert_array_equal(trigger, self.pair['truth'] ^ self.near['truth'])
        self.assertTrue(trigger[:TRAIN].any() and trigger[TRAIN:].any())

    def test_matched_worlds_and_noise(self):
        for field in ('words', 'prior', 'suffixes', 'trigger'):
            np.testing.assert_array_equal(self.pair[field], self.near[field])
        errors = self.pair['readings'] ^ self.pair['truth'][:, None]
        np.testing.assert_array_equal(errors, self.near['readings'] ^ self.near['truth'][:, None])
        self.assertEqual(errors.shape, (6144, 3))
        self.assertTrue(np.isin(errors, [0, 1]).all())
        for sensor in errors.T:
            self.assertAlmostEqual(sensor.mean(), .2, delta=.025)
        for i, j in combinations(range(3), 2):
            self.assertAlmostEqual((errors[:, i] & errors[:, j]).mean(), .04, delta=.015)

    def test_rule_only_changes_prior(self):
        blank = generate(dict(self.record, rule=ZERO), 'near')
        np.testing.assert_array_equal(blank['prior'], 0)
        self.assertTrue(self.near['prior'].any())
        for field in blank.keys() - {'prior'}:
            np.testing.assert_array_equal(blank[field], self.near[field])
        with self.assertRaises(ValueError):
            generate(self.record, 'repeat')


if __name__ == '__main__':
    unittest.main()
