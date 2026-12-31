"""Observed support, shared-context walk and disjoint contrast checks."""

import itertools
import unittest

import numpy as np

from binary.world.qwen177.discover import _blocks, _walk, contrasts


class DiscoveryTest(unittest.TestCase):
    def test_walk_both_directions(self):
        m = np.array([[3., 0], [1., 1], [0., 1], [4., 1], [2., 2]])
        expected = np.diag(1 / m.sum(1)) @ m @ np.diag(1 / m.sum(0)) @ m.T
        chunks = list(_walk(m, rows=2))
        self.assertEqual([s for s, _, _ in chunks], [0, 2, 4])
        np.testing.assert_allclose(np.vstack([a for _, a, _ in chunks]), expected)
        np.testing.assert_allclose(np.vstack([b for _, _, b in chunks]), expected.T)

    def test_every_three_bit_relation(self):
        rows = np.array(list(itertools.product((False, True), repeat=3)))
        # Independent check by enumerating all five possible partitions.
        partitions = [((0,), (1,), (2,)), ((0, 1), (2,)), ((0, 2), (1,)),
                      ((0,), (1, 2)), ((0, 1, 2),)]
        for mask in range(1, 256):
            panel = rows[(mask & (1 << np.arange(8))) != 0]
            for partition in partitions:
                sizes = [len(set(map(tuple, panel[:, part]))) for part in partition]
                if np.prod(sizes) == len(panel):
                    self.assertCountEqual(_blocks(panel), partition)
                    break

    def test_joint_dependency(self):
        # Every pair is independent even though parity binds all four.
        x = np.array(list(itertools.product((False, True), repeat=4)))
        parity = x[x.sum(1) % 2 == 0]
        self.assertEqual(_blocks(parity), [(0, 1, 2, 3)])
        profiles = np.ones((4, 2))
        self.assertEqual(contrasts(profiles, x), [])
        self.assertEqual(contrasts(profiles, parity), [(1, 0), (3, 2)])

    def test_inactive_and_disjoint(self):
        profiles = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                             [0, 0, 3], [0, 0, 3], [0, 0, 3]])
        signs = np.tile([[True], [False]], (1, 6))
        self.assertEqual(contrasts(profiles, signs), [(1, 2), (4, 3)])
        self.assertEqual(contrasts(profiles * 0, signs), [])
        self.assertEqual(contrasts(np.eye(6), signs), [])

    def test_priority(self):
        # Channels 1 and 2 have a private context, so win a sign tie.
        profiles = [[1, 0], [1, 10], [1, 10]]
        signs = np.array([[False] * 3, [True] * 3])
        self.assertEqual(contrasts(profiles, signs), [(2, 1)])
        signs[:, 2] = ~signs[:, 2]
        self.assertEqual(contrasts(profiles, signs), [(0, 1)])

    def test_bad_evidence(self):
        for value in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                contrasts([[1], [value]], [[True, True]])
        with self.assertRaises(ValueError):
            contrasts([[1], [1]], [[True]])
        with self.assertRaises(ValueError):
            contrasts([[1], [1]], np.zeros((0, 2), dtype=bool))


if __name__ == "__main__":
    unittest.main()
