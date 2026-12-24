"""Tests for the 129 practice world generators. Score streams stay sealed."""
import unittest
from unittest.mock import patch

import numpy as np

import world129 as w


class Worlds(unittest.TestCase):
    def test_signature_and_disjoint_streams(self):
        self.assertEqual(len(w.SEEDS), len(set(w.SEEDS.values())))
        self.assertEqual(w.signature(),
                         '9e7ccaaa7c059919d92f616abc561d971272a75de195ae0ad9d212bf827395d8')
        a = w.episode('smoke', 1, 16)
        b = w.episode('smoke', 2, 16)
        for field in ('labels', 'boards', 'start', 'commands'):
            self.assertFalse(np.array_equal(getattr(a, field), getattr(b, field)))
        # Give both distributions the same root. Changing how the mask is
        # drawn must not affect calibration, commands or the forecast start.
        with patch.dict(w.SEEDS, stress=w.SEEDS['smoke']):
            c = w.episode('stress', 1, 16)
        for field in ('boards', 'bits', 'start', 'commands'):
            np.testing.assert_array_equal(getattr(a, field), getattr(c, field))
        np.testing.assert_array_equal(a.labels[..., 0], c.labels[..., 0])
        self.assertFalse(np.array_equal(a.labels[..., 1], c.labels[..., 1]))

    def test_catalogue_and_all_boards(self):
        self.assertEqual(w.LINES.shape, (1848, 24))
        self.assertEqual(len(np.unique(w.LINES, axis=0)), 1848)
        np.testing.assert_array_equal(w.LINES.sum(1), 6)
        np.testing.assert_array_equal(w.LINES.sum(0), 462)
        self.assertFalse((w.LINES[:, 1::2].any(1) & w.LINES[:, ::2].any(1)).any())
        for split in ('smoke', 'stress'):
            e = w.episode(split, 7, 32)
            self.assertEqual(e.boards.shape, (32, 5, 24, 24))
            self.assertEqual(e.bits.shape, (32, 5))
            self.assertEqual(e.bits.dtype, np.int64)
            self.assertEqual(e.boards.dtype, np.bool_)
            np.testing.assert_array_equal(e.bits[:, :4], np.tile([0, 0, 1, 1], (32, 1)))
            self.assertEqual(set(e.bits[:, 4]), {0, 1})
            lines = np.where(e.bits[..., None, None], e.boards.swapaxes(2, 3), e.boards)
            np.testing.assert_array_equal(lines.sum(axis=-1), 6)
            self.assertFalse((lines[..., ::2].any(-1) & lines[..., 1::2].any(-1)).any())

    def test_smoothing_powers_and_materials(self):
        rng = np.random.default_rng(393)
        ref = rng.normal(size=(24, 24))
        z = ref.copy()
        for i in range(1, 9):
            for axis in (0, 1):
                ref = 2*ref + np.roll(ref, 1, axis=axis) + np.roll(ref, -1, axis=axis)
            if i in (3, 5, 8):
                k = w.FILTERS[(3, 5, 8).index(i)]
                np.testing.assert_allclose(k @ z @ k, ref, rtol=1e-10, atol=1e-6)
        e = w.episode('smoke', 8, 64)
        self.assertEqual(e.labels.shape, (64, 24, 24, 2))
        self.assertEqual(e.labels.dtype, np.bool_)
        np.testing.assert_array_equal(e.labels[..., 0].sum((1, 2)), 288)
        mask = e.labels[..., 0] ^ e.labels[..., 1]
        self.assertEqual(set(mask.sum((1, 2))), {0, 288, 576})

    def test_wrapped_voronoi_matches_explicit_distances(self):
        seeds = np.random.default_rng(987).permutation(576)[:8]
        positions = [divmod(int(i), 24) for i in seeds]
        actual = w._voronoi(np.random.default_rng(987), 1)[0]
        for y, x in np.ndindex(24, 24):
            costs = [min((r+dy-y)**2 + (c+dx-x)**2
                         for dx in (-24, 0, 24) for dy in (-24, 0, 24))
                     for r, c in positions]
            self.assertEqual(actual[y, x], costs.index(min(costs)) < 4)

    def test_forecasts_and_extra_rollouts(self):
        e = w.episode('smoke', 9, 16)
        start, words = w.futures('smoke', 9, 16)
        for s, c, shape in ((e.start, e.commands, (16,)), (start, words, (16, 4))):
            self.assertEqual(s.dtype, np.bool_)
            self.assertEqual(c.dtype, np.int64)
            self.assertEqual(s.shape, (*shape, 24, 24))
            self.assertEqual(c.shape, (*shape, 16))
            self.assertEqual(set(c.flat), {0, 1})
            np.testing.assert_array_equal(s.sum((-2, -1)), 144)
            self.assertTrue((s.sum(-1) != 6).any())
        self.assertEqual(len(np.unique(start.reshape(-1, 576), axis=0)), 64)
        self.assertFalse((start == e.start[:, None]).all((-1, -2)).any())
        with self.assertRaises(ValueError):
            w.futures('validation', 0, 1)
        with self.assertRaises(ValueError):
            w.episode('smoke', -1, 1)
        with self.assertRaises(ValueError):
            w.episode('smoke', 0, 0)
