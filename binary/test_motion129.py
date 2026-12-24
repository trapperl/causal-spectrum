"""129. Check the local laws and all 118,272 legal line assignments."""
from itertools import combinations, product
from unittest import TestCase, skipIf

import numpy as np

import motion129 as motion
from theorem127 import criterion


N = motion.N


class Motion(TestCase):
    def test_all_legal_lines(self):
        # The remaining boards and directions are irrelevant to this line.
        runs = np.array([sites for parity in (0, 1)
                         for sites in combinations(range(parity, N, 2), 6)])
        self.assertEqual(len(runs), 1848)
        self.assertTrue(all(criterion(N, (-1, 1), sites) for sites in runs))
        panels = np.zeros((len(runs), N), bool)
        np.put_along_axis(panels, runs, True, axis=1)
        for start in range(0, 64, 8):
            picks = np.arange(start, start+8)[:, None, None]
            bits = ((picks >> np.arange(6)) & 1).astype(bool)
            positive = np.zeros((8, len(runs), N), bool)
            np.put_along_axis(positive, runs[None], bits, axis=-1)
            x = np.broadcast_to(panels, positive.shape).reshape(-1, N, N)
            signs = positive.reshape(x.shape)
            for b in (0, 1):
                board = x.swapaxes(-2, -1) if b else x
                command = np.full(len(x), b, int)
                truth = np.zeros((*x.shape, 2), bool)
                truth[..., b] = signs.swapaxes(-2, -1) if b else signs
                reply = motion.step_np(board, truth, command)
                np.testing.assert_array_equal(motion.read_np(board, reply, command), truth)

    def test_every_radius_two_neighborhood(self):
        cases = np.array(list(product((0, 1, 2), repeat=5)))
        expected = []
        for line in cases:
            targets = {i: i + (1 if v == 2 else -1) for i, v in enumerate(line) if v}
            def fills(t):
                return not line[t] and list(targets.values()).count(t) == 1
            expected.append(not fills(targets[2]) if line[2] else fills(2))
        for b in (0, 1):
            command = np.full(len(cases), b)
            x = np.zeros((len(cases), N, N), bool)
            links = np.zeros((*x.shape, 2), bool)
            for i in range(5):
                y, z = (i-2)*b, (i-2)*(1-b)
                x[:, y, z] = cases[:, i] != 0
                links[:, y, z, b] = cases[:, i] == 2
            actual = motion.step_np(x, links, command)
            np.testing.assert_array_equal(actual[:, 0, 0], expected)
            np.testing.assert_array_equal(actual, motion.forecast_np(x, links, command))
            np.testing.assert_array_equal(actual.sum((1, 2)), x.sum((1, 2)))

    def test_shared_world_across_candidates(self):
        _, x, links, b = motion._practice()
        directions = links[:, :1]
        y = motion.step_np(x, directions, b)
        mask = motion.observed_np(x, b)
        self.assertEqual(mask.shape, (*x.shape, 2))
        np.testing.assert_array_equal(mask.sum((-1, -2, -3)), 144)
        np.testing.assert_array_equal(mask[..., 0], x & ~b[..., None, None])
        np.testing.assert_array_equal(mask[..., 1], x & b[..., None, None])
        np.testing.assert_array_equal(motion.read_np(x, y, b), mask & directions)
        np.testing.assert_array_equal(y, motion.forecast_np(x, directions, b))
        for i in range(x.shape[1]):
            expected = motion.step_np(x[:, i], links[:, 0], b[:, i])
            np.testing.assert_array_equal(y[:, i], expected)

    @skipIf(motion.torch is None, 'Requires PyTorch')
    def test_torch_cpu(self):
        self.assertEqual(motion.parity('cpu')['mismatches'], 0)
        torch = motion.torch
        _, panels, links, commands = motion._practice()
        x, d = torch.from_numpy(panels), torch.from_numpy(links[:, :1])
        c = torch.from_numpy(commands).long()
        y = motion.step(x, d, c)
        self.assertTrue(torch.equal(y, motion.forecast(x, d, c)))
        self.assertTrue(torch.equal(motion.read(x, y, c), motion.observed(x, c) & d))
