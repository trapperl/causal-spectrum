"""130. Test geometry and signed readings against independent enumerations."""
from itertools import combinations
import sys
import unittest

import numpy as np

import motion129
import read130 as reader
import theorem127
import world129


def catalogue():
    """Check every six-subset against the original graph criterion."""
    sites = list(combinations(range(24), 6))
    lines = np.zeros((len(sites), 24), bool)
    np.put_along_axis(lines, np.asarray(sites), True, axis=1)
    ok = reader.legal(lines)
    graph = np.array([theorem127.criterion(24, (-1, 1), s) for s in sites])
    np.testing.assert_array_equal(ok, graph)
    return lines, ok


def exhaustive():
    """Recover all 64 assignments on every legal line, in bounded batches."""
    lines, ok = catalogue()
    valid = lines[ok]
    pad = (-len(valid)) % 24
    padded = np.concatenate([valid, valid[:pad]])
    plus = ((np.arange(64)[:, None, None] >> np.arange(6)) & 1).astype(bool)
    for i in range(0, len(padded), 384):
        chunk = padded[i:i+384]
        sites = np.nonzero(chunk)[1].reshape(len(chunk), 6)
        # Count explicit proposals and perform moves only to empty destinations
        # with a single sender. The reader sees just the resulting occupancy.
        dest = (sites[None] + np.where(plus, 1, -1)) % 24
        shape = (64, len(chunk), 24)
        initial = np.broadcast_to(chunk, shape)
        counts = np.zeros(shape, 'u1')
        np.add.at(counts, (np.arange(64)[:, None, None],
                           np.arange(len(chunk))[None, :, None], dest), 1)
        entered = ~initial & (counts == 1)
        left = np.take_along_axis(entered, dest, axis=-1)
        after = entered | initial
        np.put_along_axis(after, sites[None], ~left, axis=-1)
        expected = np.zeros(shape, bool)
        np.put_along_axis(expected, sites[None], plus, axis=-1)
        boards = initial.reshape(-1, 24, 24)
        readings = reader.read(boards, after.reshape(boards.shape), 0)
        np.testing.assert_array_equal(readings[..., 0], expected.reshape(boards.shape))
        if readings[..., 1].any():
            raise ValueError('Spurious opposite direction')
    return dict(subsets=len(lines), legal=len(valid), assignments=64*len(valid))


class Readings(unittest.TestCase):
    def test_every_placement(self):
        lines, ok = catalogue()
        self.assertEqual(len(ok), 134596)
        self.assertEqual(int(ok.sum()), 103816)
        adjacent = (lines & np.roll(lines, 1, axis=-1)).any(axis=-1)
        self.assertEqual(int((adjacent & ok).sum()), 79064)
        self.assertFalse((~adjacent & ~ok).any())

    def test_independent_replies_at_seam_and_occupied_endpoints(self):
        # Include maximally long chains and endpoints blocked from either end.
        examples = [(0, 1, 3, 5, 7, 9), (0, 2, 4, 6, 8, 23), (0, 1, 4, 5, 8, 9),
                    (0, 2, 4, 6, 20, 22), (0, 4, 6, 9, 12, 14)]
        for sites in examples:
            x = sum(1 << i for i in sites)
            proposals = list(theorem127.subsets(x))
            replies = [theorem127.response(24, (-1, 1), sites, d) for d in proposals]
            self.assertEqual(len(set(replies)), 64)
            def make(values):
                line = ((np.asarray(values)[..., None] >> np.arange(24)) & 1).astype(bool)
                grid = np.broadcast_to(line[..., None, :], (64, 24, 24))
                return np.stack((grid, grid.swapaxes(-2, -1)), axis=1)
            commands = np.array([0, 1])
            expected = motion129.observed_np(make(proposals), commands)
            actual = reader.read(make(x), make(replies), commands)
            np.testing.assert_array_equal(actual, expected)

    def test_agreement_with_129(self):
        e = world129.episode('smoke', 130, 32)
        y = motion129.step_np(e.boards, e.labels[:, None], e.bits)
        p = reader.read(e.boards, y, e.bits)
        np.testing.assert_array_equal(p, motion129.read_np(e.boards, y, e.bits))
        self.assertEqual(p.dtype, np.bool_)

    def test_reject_nonidentifying_lines_and_impossible_replies(self):
        board = np.zeros((24, 24), bool)
        board[:, [0, 1, 3, 5, 7, 8]] = True
        self.assertFalse(reader.legal(board).any())
        labels = np.zeros((*board.shape, 2), bool)
        with self.assertRaisesRegex(ValueError, 'guarantee'):
            reader.read(board, motion129.step_np(board, labels, 0), 0)
        board[:, 8] = False
        with self.assertRaisesRegex(ValueError, 'six grains'):
            reader.read(board, board, 0)
        board[:, 9] = True
        y = motion129.step_np(board, labels, 0)
        for k in (1, 12):
            changed = y.copy()
            changed[0, k] ^= True
            with self.assertRaisesRegex(ValueError, 'Inconsistent'):
                reader.read(board, changed, 0)
        for x, result, b in ((board[0], y, 0), (board, y[0], 0),
                             (board, y, 2), (board*2, y, 0), (board, y*2, 0)):
            with self.assertRaises(ValueError):
                reader.read(x, result, b)
        with self.assertRaises(ValueError):
            reader.legal(np.zeros(23, bool))


if __name__ == '__main__':
    if sys.argv[1:] == ['--exhaustive']:
        print(exhaustive())
    else:
        unittest.main()
