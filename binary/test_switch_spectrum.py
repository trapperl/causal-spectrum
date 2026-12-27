"""Independent checks using the original training and validation switches."""
import unittest

import numpy as np

from jepa import world
from switch_spectrum import Switches
from switch_spectrum_run import camera, training


class SwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h, cls.f, _ = training(11, 8)
        cls.model = Switches(cls.h, cls.f)

    def test_input_boundary(self):
        with self.assertRaises(ValueError):
            Switches(self.h.astype(np.float32), self.f)
        with self.assertRaises(ValueError):
            Switches(self.h, self.f[:-1])

    def test_training_panel_reconstruction_and_button_permutation(self):
        exact = np.sign((self.f.astype(np.int16) - self.h[:, -1:, :]).sum(axis=2))
        np.testing.assert_array_equal(self.model.predict(self.h), exact)
        order = [2, 3, 1, 0]
        swapped = Switches(self.h, self.f[:, order])
        np.testing.assert_array_equal(swapped.predict(self.h), exact[:, order])
        self.assertEqual(swapped.groups, [self.model.groups[i] for i in order])

    def test_action_probes_recover_empirical_class(self):
        tree = self.model.probes()
        reps = self.model.table.representatives()
        for label, key in enumerate(reps):
            node = tree
            while isinstance(node, dict):
                outcome = self.model.table.row(key, node['action'])
                self.assertEqual(len(outcome), 1)
                node = dict(node['branches'])[outcome]
            self.assertEqual(node, label)

    def test_unseen_silence_abstains_and_split_is_disjoint(self):
        sets = [set(map(tuple, a)) for a in world.split_layouts().values()]
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
        h, _ = world.panel(world.split_layouts()['validation'], 1730)
        hidden = camera(h[:, -1:, :].repeat(4, axis=1))
        self.assertFalse(self.model.predict(hidden).any())


if __name__ == '__main__':
    unittest.main()
