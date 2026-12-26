"""Checks on the external chess microphones. No model or chess engine needed."""
import unittest

import numpy as np

import rail_sound as sound


class TestSound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.moves = np.arange(160, dtype=np.int32) * 23
        cls.seed = 15031
        cls.samples = sound.render(cls.moves, cls.seed)

    def test_pcm_and_replay(self):
        p = self.samples
        self.assertEqual(p.shape, (160, 3, 4096))
        self.assertEqual(p.dtype, np.dtype('<i2'))
        self.assertTrue(p.flags.c_contiguous)
        self.assertTrue(np.array_equal(p, sound.render(self.moves, self.seed)))
        self.assertFalse(np.array_equal(p, sound.render(self.moves, self.seed+1)))
        self.assertTrue(np.array_equal(p[:33], sound.render(self.moves[:33], self.seed)))

    def test_only_location_matters(self):
        p, h = self.samples, sound.HALF
        # Change the promotion type while keeping the same mechanical action.
        for code in (2, 5):
            other = sound.render(self.moves | (code << 12), self.seed)
            self.assertTrue(np.array_equal(other, p))
        # Changing one contact changes only that half of the clip.
        different_source = sound.render(self.moves ^ 7, self.seed)
        different_target = sound.render(self.moves ^ (56 << 6), self.seed)
        self.assertTrue(np.array_equal(different_source[:, :, h:], p[:, :, h:]))
        self.assertTrue(np.array_equal(different_target[:, :, :h], p[:, :, :h]))
        for changed in (different_source, different_target):
            self.assertTrue(np.all(np.any(p != changed, axis=(1, 2))))

    def test_paired_interventions(self):
        p, h = self.samples, sound.HALF
        quiet = sound.render(self.moves, self.seed, quiet=True)
        self.assertTrue(np.array_equal(quiet[:, :, h:], p[:, :, h:]))
        self.assertLessEqual(int(np.abs(quiet[:, :, :h]).max()), 250)
        decoy = sound.render(self.moves, self.seed, decoy=True)
        differences = np.any((decoy != p).reshape(len(p), 3, 2, h), axis=(1, 3))
        self.assertTrue(np.all(differences.sum(axis=1) == 1))
        self.assertTrue(np.all(differences.any(axis=0)))
        # All events start at least 108 samples into their respective half.
        for shifted in (False, True):
            changed = sound.render(self.moves ^ 4095, self.seed, shifted=shifted)
            for start in (0, h):
                self.assertTrue(np.array_equal(changed[:, :, start:start+108],
                                               p[:, :, start:start+108]))


if __name__ == '__main__':
    unittest.main()
