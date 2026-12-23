"""Independent checks for sensor identities, ambiguity and query outcomes."""
from itertools import combinations, product
import unittest

import numpy as np

from evidence_world import paid, panel, table

STATES = np.array(list(product(range(2), repeat=3)), dtype=np.uint8)


class EvidenceWorldTests(unittest.TestCase):
    def test_polarity_and_gate_family(self):
        for seed in (11, 22, 33, 44, 55):
            readings = table(seed)
            self.assertEqual(readings.shape, (8, 9))
            self.assertEqual(readings.dtype, np.uint8)
            np.testing.assert_array_equal(readings, table(seed))
            # Before polarity inversion, every sensor is zero on state 000.
            patterns = (readings ^ readings[0]).T
            self.assertEqual(len(set(map(tuple, patterns))), 9)
            self.assertEqual(set(map(tuple, patterns[:3])),
                             {tuple(a ^ b) for a, b in combinations(STATES.T, 2)})
            gates = set(map(tuple, patterns[3:]))
            for a, b in combinations(STATES.T, 2):
                self.assertIn(tuple(a*b), gates)
                self.assertEqual(sum(k in gates for k in (tuple((1-a)*b), tuple((1-b)*a))), 1)
            self.assertTrue((readings[:, :3] == readings[::-1, :3]).all())
            self.assertTrue(((readings[:, 3:] != readings[::-1, 3:]).sum(1) == 3).all())
        self.assertFalse(np.array_equal(table(11)[0], table(22)[0]))

    def test_exact_ambiguity_over_all_panels(self):
        for seed in (11, 22, 33, 44, 55):
            readings = table(seed)
            for truth in readings:
                sizes = []
                for gate in range(3, 9):
                    cols = [0, 1, 2, gate]
                    sizes.append((readings[:, cols] == truth[cols]).all(1).sum())
                self.assertEqual(sorted(sizes), [1, 1, 1, 2, 2, 2])

    def test_same_draws_for_counterfactual_states(self):
        f = np.tile(STATES, (128, 1))
        p = panel(33, f, 17)
        self.assertEqual(p.dtype, np.int8)
        np.testing.assert_array_equal(p, panel(33, f, 17))
        np.testing.assert_array_equal(p < 0, panel(33, 1-f, 17) < 0)
        self.assertFalse(np.array_equal(p, panel(33, f, 18)))
        self.assertTrue((p[:, :3] >= 0).all())
        self.assertTrue(((p[:, 3:] == -1).sum(1) == 5).all())
        self.assertTrue(((p[:, 3:] >= 0).sum(0) > 0).all())
        exact = np.tile(table(33), (128, 1))
        np.testing.assert_array_equal(p[p >= 0], exact[p >= 0])
        clean = paid(33, f, 17, 0)
        self.assertEqual(clean.shape, (len(f), 9, 9))
        self.assertEqual(clean.dtype, np.uint8)
        self.assertTrue((clean == exact[:, :, None]).all())
        np.testing.assert_array_equal(1-clean, paid(33, f, 17, 100))
        noisy = paid(33, f, 17)
        self.assertFalse(np.array_equal(noisy, paid(33, f, 18)))
        self.assertTrue(((noisy == clean) | (paid(33, f, 17, 25) != clean)).all())
        error = noisy ^ clean
        np.testing.assert_array_equal(error, paid(33, 1-f, 17) ^ paid(33, 1-f, 17, 0))
        self.assertTrue((error[:, :, 1:] != error[:, :, :1]).any())
        self.assertTrue((paid(33, f, 17, stuck=True) == noisy[:, :, :1]).all())

    def test_invalid_input(self):
        for noise in (True, -1, 101, 0.5):
            with self.assertRaises(ValueError):
                paid(11, STATES, 12, noise)
        for f in (STATES[0], STATES[:, :2], [[1, 2, 1]]):
            with self.assertRaises(ValueError):
                panel(11, f, 12)


if __name__ == '__main__':
    unittest.main()
