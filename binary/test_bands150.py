"""Check selection, probabilities and causality independently of the batch code."""

from fractions import Fraction
import unittest

import numpy as np

from binary import bands150 as b, strokes146 as s


class BandsTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(54150)
        self.train = (self.rng.random((128, 28, 28)) < .22).astype(np.uint8)
        self.ranks = b.tie_ranks(100, 7)

    def test_rank_is_only_a_tie_breaker(self):
        t = np.zeros_like(self.train)
        pages = np.zeros((6, 7, 28, 28), np.uint8)
        t[:8, 0, 0] = 1
        order = np.tile(np.arange(128), (7, 1))
        out = b.choose(t, pages, 1, order)
        np.testing.assert_array_equal(out[0, 0], np.arange(8, 16))
        np.testing.assert_array_equal(out[2, 0], np.arange(8, 16))
        np.testing.assert_array_equal(out[1, 0], np.arange(72, 80))
        for i in range(1, 7):
            slots = b.choose(t*0, pages, i, self.ranks)
            for j in range(7):
                expected = np.where(self.ranks[j] < 8)[0]
                np.testing.assert_array_equal(slots[2, j], expected)
                np.testing.assert_array_equal(slots[1, j], np.sort((expected+64) % 128))

    def test_no_current_or_future_rows_in_selection(self):
        pages = self.rng.integers(2, size=(6, 7, 28, 28), dtype=np.uint8)
        for i in range(1, 7):
            alt, other = pages.copy(), self.train.copy()
            alt[:, :, 4*i:] ^= 1
            other[:, 4*i:] ^= 1
            before = b.choose(self.train, pages, i, self.ranks)
            np.testing.assert_array_equal(before, b.choose(other, alt, i, self.ranks))
            for mode in range(3):
                page = pages[3+mode, 0]
                def tile_vector(x):
                    width = 4 if mode else 28
                    return np.array([int(x[y:y+4, c:c+width].sum()) for y in range(0, 4*i, 4)
                                     for c in range(0, 28, width)])
                current = tile_vector(page)
                distances = [abs(tile_vector(x)-current).sum() for x in self.train]
                best = sorted(range(128), key=lambda j: (distances[j], self.ranks[0, j]))[:8]
                expected = sorted((j+(64 if mode == 1 else 0)) % 128 for j in best)
                np.testing.assert_array_equal(before[mode, 0], expected)

    def test_spatial_control_ignores_ink_location(self):
        t = np.zeros_like(self.train)
        t[:120, :4, 0] = t[120:, :4, 27] = 1
        pages = np.tile(t[-1], (6, 7, 1, 1))
        order = np.tile(np.arange(128), (7, 1))
        ink, shuffled, spatial = b.choose(t, pages, 1, order)
        np.testing.assert_array_equal(ink[0], np.arange(8))
        np.testing.assert_array_equal(spatial[0], np.arange(120, 128))
        np.testing.assert_array_equal(shuffled[0], np.arange(56, 64))

    def test_probabilities_against_independent_fractions(self):
        codes = s.contexts(self.train).reshape(128, 784)
        ink = self.train.reshape(128, 784)
        tables, _ = s._fit(ink, codes, np.zeros((2, 1024), np.int64))
        for place in (0, 18, 112, 127, 549, 783):
            q = self.rng.integers(1024, size=(6, 7))
            q[:, :3] = codes[:3, place]
            slots = self.rng.integers(128, size=(3, 7, 8)) if place >= 112 else None
            if slots is None:
                q[3:] = q[1]
            p = b.probabilities(tables, codes, ink, place, q, slots)
            for row, j in np.ndindex(6, 7):
                scaled = row == 1 or (row >= 3 and slots is None)
                if row == 0 or scaled:
                    bank = range(128)
                elif row == 2:
                    bank = range(8)
                else:
                    bank = slots[row-3, j]
                weight = Fraction(1, 16) if scaled else Fraction(1)
                parent = s.SCALE//5
                for bits, trust in zip(s.LEVELS, s.TRUST, strict=True):
                    matches = [i for i in bank if (q[row, j]-codes[i, place]) % (2**bits) == 0]
                    k = sum(int(ink[i, place]) for i in matches)
                    p0 = (s.SCALE*weight*k+trust*parent)/(weight*len(matches)+trust)
                    parent = int(p0+Fraction(1, 2))
                self.assertEqual(p[row, j], min(998000, max(2000, parent)))

    def test_both_replays_and_counterfactual_future(self):
        u = self.rng.integers(s.SCALE, size=(7, 28, 28), dtype=np.int64)
        drawings, states = b.draw(self.train, u, self.ranks)
        for arm, count in ((0, 128), (2, 8)):
            ref = s.draw(self.train[:count], np.zeros((2, 1024), np.int64), u)
            np.testing.assert_array_equal(drawings[arm], ref[0])
        self.assertTrue((drawings[3:, :, :4] == drawings[1, :, :4]).all())
        self.assertTrue((drawings[-1] != drawings[1]).any())
        alt, v = self.train.copy(), u.copy()
        alt[:, 13:] ^= 1
        v[:, 13:] = s.SCALE-1-u[:, 13:]
        other, weights = b.draw(alt, v, self.ranks)
        np.testing.assert_array_equal(drawings[:, :, :13], other[:, :, :13])
        np.testing.assert_array_equal(states[:3], weights[:3])
        for i in range(1, 7):
            np.testing.assert_array_equal(states[i-1], b.choose(self.train, drawings, i, self.ranks))

    def test_invalid_inputs(self):
        for shape in ((0, 28, 28), (4, 28), (3, 27, 28)):
            with self.assertRaises(ValueError):
                b.draw(self.train, np.zeros(shape, np.int64), self.ranks)
        for v in (-1, s.SCALE):
            with self.assertRaises(ValueError):
                b.draw(self.train, np.full((7, 28, 28), v, np.int64), self.ranks)
        with self.assertRaises(ValueError):
            b.draw(self.train, np.zeros((7, 28, 28), np.int64), self.ranks*0)
