"""Check the 130 line optimizer against exhaustive, independent references."""
from itertools import combinations, islice
from unittest import TestCase

import numpy as np

import forest130 as solver
import menu129
import read130
import theorem127
import world129


def brute(weights, mode):
    """Maximize by enumerating all subsets. Check the original landing graph."""
    def choices():
        for sites in combinations(np.flatnonzero(weights >= 0).tolist(), 6):
            pairs = sum((i+1) % 24 in sites for i in sites)
            parity = len({i % 2 for i in sites}) == 1
            if mode == 'parity' and not parity:
                continue
            if mode == 'separated' and pairs:
                continue
            if mode == 'forest' and not theorem127.criterion(24, (-1, 1), sites):
                continue
            score = sum(int(weights[i]) for i in sites)
            # Enumerating combinations in ascending order supplies the last tie rule.
            yield (score, parity, parity and sites[0] % 2 == 0, -pairs), sites
    (score, *_), sites = max(choices(), key=lambda entry: entry[0], default=((-1,), ()))
    return score, sites


class Forest(TestCase):
    def test_all_six_origin_lines(self):
        # Offer exactly six eligible sites. They are forced iff readable.
        choices = combinations(range(24), 6)
        counts = np.zeros(3, int)
        while batch := list(islice(choices, 1536)):
            allowed = np.zeros((len(batch), 24), bool)
            np.put_along_axis(allowed, np.array(batch), True, axis=1)
            legal = read130.legal(allowed)
            separated = ~(allowed & np.roll(allowed, 1, axis=1)).any(1)
            counts += [len(batch), legal.sum(), separated.sum()]
            w = np.where(allowed, 0, -1)
            for mode, valid in ((True, legal), (False, separated)):
                masks = solver._cyclic(w, mode)
                np.testing.assert_array_equal(masks != 0, valid)
                np.testing.assert_array_equal(solver._unpack(w, masks)[0], allowed & valid[:, None])
        np.testing.assert_array_equal(counts, [134596, 103816, 24752])

    def test_exhaustive_weighted_subsets(self):
        rng = np.random.default_rng(13013)
        lines = np.full((32, 24), -1, dtype=np.int64)
        for i, line in enumerate(lines):
            selected = rng.choice(24, size=6+i % 7, replace=False)
            line[selected] = rng.integers([1, 3, 200, 100_000_001][i % 4], size=len(selected))
        # Equal utility on both parities. Even wins despite lower odd index.
        lines[0] = -1
        lines[0, 1:13] = 100_000_000
        for mode in ('parity', 'separated', 'forest'):
            rows, scores = solver._lines(lines, mode)
            for line, row, score in zip(lines, rows, scores, strict=True):
                best, selected = brute(line, mode)
                self.assertEqual(score, best)
                self.assertEqual(tuple(np.flatnonzero(row)), selected)

    def test_parity_matches_129_and_relaxation_is_monotone(self):
        e = world129.episode('smoke', 130, 35)
        eligible = ~e.boards[:, :4].reshape(-1, 2, 2, 24, 24).any(axis=2).transpose(0, 2, 3, 1)
        p = np.random.default_rng(13014).random(e.labels.shape, dtype='f4')
        p[0] = .5
        q = np.rint(4096*p).astype('i8')
        weights = q*(4096-q)//1024
        panels, bits, controls = menu129.make_np(~eligible, p, 'smoke', 130)
        key = (np.arange(len(p)), controls['variance'])
        previous = None
        for mode in ('parity', 'separated', 'forest'):
            cmd, board, total = solver.design(eligible, weights, mode)
            active = np.where(cmd[:, None, None], eligible[..., 1], eligible[..., 0])
            utility = np.where(cmd[:, None, None], weights[..., 1], weights[..., 0])
            self.assertFalse((board & ~active).any())
            self.assertEqual(board.dtype, np.bool_)
            self.assertEqual(total.dtype, np.int64)
            np.testing.assert_array_equal(total, (board*utility).sum((1, 2)))
            self.assertTrue(read130.legal(np.where(cmd[:, None, None], board.swapaxes(1, 2), board)).all())
            if mode == 'parity':
                np.testing.assert_array_equal(cmd, bits[key])
                np.testing.assert_array_equal(board, panels[key])
            else:
                self.assertTrue((total >= previous).all())
                self.assertTrue((total > previous).any())
            previous = total
            # The all-tie first world keeps the parity solution in every mode.
            np.testing.assert_array_equal(board[0], panels[key][0])
            self.assertEqual(cmd[0], 0)

    def test_invalid_input_and_one_feasible_axis(self):
        eligible = np.zeros((1, 24, 24, 2), bool)
        w = np.full(eligible.shape, 100_000_000, dtype='u8')
        with self.assertRaises(ValueError):
            solver.design(eligible, w)
        eligible[..., 1] = True
        cmd, board, score = solver.design(eligible, w)
        self.assertEqual((cmd[0], board.sum(), score[0]), (1, 144, 14_400_000_000))
        for invalid in (w.astype(float), w+1, -w.astype('i8'), w[0], w[..., :1]):
            with self.assertRaises(ValueError):
                solver.design(eligible, invalid)
        with self.assertRaises(ValueError):
            solver.design(eligible, w, 'bad')
