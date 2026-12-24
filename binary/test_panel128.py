"""128. Exhaust cyclic lines and check the board optimizer on synthetic scores."""
from functools import lru_cache
from unittest import TestCase

import numpy as np

import panel128 as panel
import theorem127 as theorem
import world126 as world


N = world.N


def _reference(lines):
    """Scalar recursion for a single command, using integer scores."""
    values = []
    for line in lines.tolist():
        values.append([max(sum(w for i, w in enumerate(line) if int(mask) >> i & 1)
                           for mask in group) for group in panel._catalogue()])

    @lru_cache(maxsize=None)
    def optimum(j, grains):
        if not 0 <= grains <= (N-j)*(N//2):
            return -np.inf
        if j == N:
            return 0
        return max(score+optimum(j+1, grains-k) for k, score in enumerate(values[j]))

    return optimum(0, world.GRAINS)


class Questions(TestCase):
    def test_all_lines_and_assignments(self):
        # Enumerate complete replies (including departures) independently
        # of the graph criterion. The axis transpose gives the same test.
        groups = panel._catalogue()
        self.assertEqual(list(map(len, groups)), [1, 12, 66, 208, 387, 384, 124])
        valid = {int(code) for group in groups for code in group}
        for mask in range(1 << N):
            sites = [i for i in range(N) if mask >> i & 1]
            replies = {theorem.response(N, (-1, 1), sites, directions)
                       for directions in theorem.subsets(mask)}
            self.assertEqual(mask in valid, len(replies) == 1 << len(sites), mask)

    def test_cost_optimum_and_orientation(self):
        weights = np.random.default_rng(128).integers(30, size=(5, N, N, 2))
        weights[0, ..., 0] = 0
        weights[1, ..., 1] = 0
        command, boards, sums = panel.design(weights)
        self.assertEqual(boards.dtype, np.uint8)
        np.testing.assert_array_equal(boards.sum((1, 2)), world.GRAINS)
        np.testing.assert_array_equal(command[:2], [1, 0])
        valid = {int(code) for group in panel._catalogue() for code in group}
        for w, b, x, score in zip(weights, command, boards, sums, strict=True):
            expected = [_reference(w[..., 0]), _reference(w[..., 1].T)]
            self.assertEqual(b, np.argmax(expected))
            self.assertEqual(score, max(expected))
            self.assertEqual(score, (x*w[..., b]).sum())
            for line in x.T if b else x:
                self.assertIn(int(line @ (1 << np.arange(N))), valid)

    def test_joint_reading_can_outperform_private_destinations(self):
        # Three senders on a path. The middle sender has no private landing.
        x = np.zeros((N, N), 'u1')
        x[:, [0, 2, 4]] = 1
        self.assertEqual(int(world.readable(x[None], 0).sum()), 24)
        w = np.zeros((2, N, N, 2))
        w[0, ..., 0] = x
        w[1, ..., 1] = x.T
        command, boards, sums = panel.design(w)
        np.testing.assert_array_equal(command, [0, 1])
        np.testing.assert_array_equal(boards, [x, x.T])
        np.testing.assert_array_equal(sums, world.GRAINS)

    def test_ties_across_batch_boundary(self):
        w = np.zeros((65, N, N, 2))
        command, boards, sums = panel.design(w)
        np.testing.assert_array_equal(command, 0)
        np.testing.assert_array_equal(sums, 0)
        first = int(panel._catalogue()[-1][0])
        expected = np.zeros((N, N), 'u1')
        expected[:6] = (first >> np.arange(N)) & 1
        np.testing.assert_array_equal(boards, np.broadcast_to(expected, boards.shape))

    def test_invalid_input(self):
        w = np.zeros((1, N, N, 2))
        for bad in (w[0], w[:0], w[..., :1], w-1, w+np.nan, w+np.inf, w+1j):
            with self.assertRaises(ValueError):
                panel.design(bad)
