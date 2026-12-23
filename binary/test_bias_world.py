"""Check the hidden interventions, pairing and sequence split independently."""
from itertools import combinations
import unittest

import numpy as np

from bias_world import FAMILIES, TEST, TRAIN, stream, streams
from discovery_policy import output


MEMORY = dict(next=[[1, 0, 2], [2, 0, 1], [0, 2, 1]], out=[0, 1, 1])


class BiasWorldTests(unittest.TestCase):
    def setUp(self):
        self.worlds = streams(MEMORY, 111, 13)

    def test_word_boundary_and_reference_predictions(self):
        world = self.worlds['stable']
        words = world['words']
        self.assertEqual(words.shape, (768, 64))
        self.assertEqual((TRAIN, TEST), (512, 256))
        self.assertEqual(len(set(map(bytes, words))), len(words))
        self.assertTrue(np.isin(words, [-1, 0, 1, 2]).all())
        lengths = (words != -1).sum(axis=1)
        np.testing.assert_array_equal(words == -1, np.arange(64) >= lengths[:, None])
        self.assertTrue(np.isin(lengths[:TRAIN], range(12, 31)).all())
        self.assertTrue(np.isin(lengths[TRAIN:], range(40, 65)).all())
        expected = [output(MEMORY, w[:k]) for w, k in zip(words, lengths)]
        np.testing.assert_array_equal(world['prior'], expected)

    def test_matching_and_determinism(self):
        self.assertEqual(tuple(self.worlds), FAMILIES)
        base = self.worlds['stable']
        self.assertEqual(base['x'].shape, (768, 8))
        self.assertEqual(base['readings'].shape, (768, 3))
        self.assertTrue(np.isin(base['x'], [0, 1]).all())
        errors = base['readings'] ^ base['truth'][:, None]
        for name, world in self.worlds.items():
            np.testing.assert_array_equal(world['words'], base['words'])
            np.testing.assert_array_equal(world['prior'], base['prior'])
            if name != 'unseen':
                np.testing.assert_array_equal(world['x'], base['x'])
            np.testing.assert_array_equal(world['readings'] ^ world['truth'][:, None],
                                          errors)
            repeat = stream(MEMORY, 111, 13, name)
            for key in world:
                np.testing.assert_array_equal(world[key], repeat[key])
        with self.assertRaises(ValueError):
            stream(MEMORY, 111, 13, 'unknown')
        for seed, idx in [(111, 14), (112, 13)]:
            self.assertFalse(np.array_equal(stream(MEMORY, seed, idx, 'stable')['x'],
                                            base['x']))

    def test_hidden_patterns_and_distribution_shifts(self):
        local = self.worlds['local']
        x = local['x']
        mask = local['regime'] == 1
        pairs = [(a, b, z) for a, b in combinations(range(8), 2)
                 for z in range(4) if np.array_equal(2*x[:, a] + x[:, b] == z, mask)]
        self.assertEqual(len(pairs), 1)
        a, b, z = pairs[0]
        np.testing.assert_array_equal(self.worlds['stable']['regime'], 0)
        np.testing.assert_array_equal(self.worlds['flip']['regime'], 1)
        np.testing.assert_array_equal(self.worlds['replace']['regime'], 2*mask)
        mixed = self.worlds['mixed']['regime']
        np.testing.assert_array_equal(mixed == 1, mask)
        code = 2*x[:, a] + x[:, b]
        self.assertEqual(sum(np.array_equal(mixed == 2, code == i)
                             for i in range(4)), 1)
        unseen = self.worlds['unseen']
        u = unseen['x']
        np.testing.assert_array_equal(unseen['regime'], 2*u[:, a] + u[:, b] == z)
        self.assertFalse(unseen['regime'][:TRAIN].any())
        np.testing.assert_array_equal(u[~mask], x[~mask])
        np.testing.assert_array_equal(u[TRAIN:], x[TRAIN:])
        np.testing.assert_array_equal(self.worlds['drift']['regime'],
                                      mask & (np.arange(len(x)) < TRAIN))
        for world in self.worlds.values():
            regime = world['regime']
            known = regime != 2
            np.testing.assert_array_equal(world['truth'][known],
                                          world['prior'][known] ^ regime[known])
            self.assertTrue(np.isin(world['truth'], [0, 1]).all())

    def test_independent_noise_and_random_replacement(self):
        cases = [streams(MEMORY, 112, idx) for idx in range(20)]
        worlds = [c['replace'] for c in cases] + [c['mixed'] for c in cases]
        errors = np.vstack([w['readings'] ^ w['truth'][:, None] for w in worlds[:20]])
        for i, j in combinations(range(3), 2):
            self.assertAlmostEqual((errors[:, i] & errors[:, j]).mean(), .04, delta=.01)
        for error in errors.T:
            self.assertAlmostEqual(error.mean(), .2, delta=.02)
        for bit in [0, 1]:
            alternatives = np.concatenate([w['truth'][(w['regime'] == 2)
                                                       & (w['prior'] == bit)]
                                           for w in worlds])
            self.assertAlmostEqual(alternatives.mean(), .5, delta=.05)
        # Changing memory alone leaves the random alternatives unchanged.
        other = stream(dict(MEMORY, out=[1, 0, 0]), 112, 0, 'replace')
        unknown = other['regime'] == 2
        np.testing.assert_array_equal(other['truth'][unknown], worlds[0]['truth'][unknown])


if __name__ == '__main__':
    unittest.main()
