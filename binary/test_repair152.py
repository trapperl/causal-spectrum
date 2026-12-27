"""Synthetic tests for the count learner and frozen two-pass repair."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from binary import repair152 as repair


def _observation(page, y, x, animal, style, offsets):
    """Scalar pattern and the four matching count keys, with no padded arrays."""
    bits = [(0, 0), *offsets]
    code = sum(int(page[y+dy, x+dx]) << i for i, (dy, dx) in enumerate(bits)
               if 0 <= y+dy < 28 and 0 <= x+dx < 28)
    low = code % 512
    tile = (y//4, x//4)
    return low, (animal, low), (animal, style, tile, low), (animal, style, tile, code)


def _learn(clean, damaged, styles, rule):
    counts = [defaultdict(lambda: [0, 0]) for _ in range(4)]
    for a, j, y, x in np.ndindex(clean.shape):
        keys = _observation(damaged[a, j], y, x, a, styles[a, j], repair.OFFSETS[rule])
        for table, key in zip(counts, keys):
            table[key][0] += 1
            table[key][1] += int(clean[a, j, y, x])
    return counts


def _pass(page, animal, style, counts, rule):
    """Compute in reverse traversal using the scalar training counts."""
    probability = np.empty(page.shape, np.float64)
    output = page.copy()
    for y in reversed(range(28)):
        for x in reversed(range(28)):
            keys = _observation(page, y, x, animal, style, repair.OFFSETS[rule])
            n, k = counts[0][keys[0]]
            p = (k+.5)/(n+1)
            for level in range(1, 4):
                n, k = counts[level][keys[level]]
                p = (8*p+k)/(n+8)
            probability[y, x] = p
            output[y, x] = 1 if p >= 2/3 else 0 if p <= 1/3 else page[y, x]
    return probability, output


class RepairTest(unittest.TestCase):
    def test_damage_exact_oracle_and_batch_invariance(self):
        # Include an empty sketch and force holes at opposite edges.
        source = np.random.default_rng(501).integers(2, size=(13, 28, 28), dtype=np.uint8)
        source[:3] = 0
        source[1, 0, 0] = source[2, -1, -1] = 1
        original = source.copy()
        rng = np.random.default_rng(832)
        threshold = rng.random(source.shape)
        noisy = np.where(source == 1, threshold >= .20, threshold < .01).astype(np.uint8)
        radius = rng.integers(1, 3, size=len(source))
        for j, page in enumerate(source):
            ink = np.argwhere(page)
            if len(ink):
                y, x = ink[rng.integers(len(ink))]
                r = radius[j]
                noisy[j, max(0, y-r):y+r+1, max(0, x-r):x+r+1] = 0
        for batch in (1, 5, 1024):
            with patch.object(repair, "BATCH", batch):
                np.testing.assert_array_equal(repair.damage(source, 832), noisy)
        np.testing.assert_array_equal(original, source)
        self.assertTrue(np.any(noisy[0]))

    def test_geometry_zero_padding_and_ties(self):
        ring = repair.OFFSETS["surrounding"]
        self.assertEqual(set(ring[:8]), {(y, x) for y in range(-1, 2) for x in range(-1, 2) if y or x})
        self.assertEqual(ring[8:], ((-2, 0), (0, 2), (2, 0), (0, -2)))
        causal = repair.OFFSETS["earlier"]
        self.assertEqual(causal[:8], ((0, -1), (-1, 0), (-1, -1), (-1, 1), (0, -2), (-2, 0),
                                      (-1, 2), (-1, -2)))
        self.assertEqual(set(causal), {(y, x) for y in range(-2, 1) for x in range(-2, 3)
                                       if y < 0 or x < 0})
        pages = np.zeros((2, 28, 28), np.uint8)
        pages[1, -1, -1] = 1
        for rule in repair.RULES:
            bits = repair._codes(pages, rule)
            self.assertFalse(bits[0].any())
            self.assertEqual(bits[1, 0, 0], 0)
            self.assertEqual(bits[1, -1, -1], 1)
        p = np.array([1/3, np.nextafter(1/3, 1.), np.nextafter(2/3, 0.), 2/3])
        np.testing.assert_array_equal(repair._decide(np.array([1, 1, 0, 0]), p), [0, 1, 0, 1])
        np.testing.assert_array_equal(repair._refine(p, np.zeros((4, 2), np.int32)), p)

    def test_gap_closes_using_future_neighbor_and_stray_is_removed(self):
        dirty = np.zeros((80, 28, 28), np.uint8)
        dirty[:, 6, 5] = dirty[::2, 6, 7] = dirty[:, 16, 16] = 1
        clean = dirty.copy()
        clean[:, 16, 16] = 0
        clean[::2, 6, 6] = 1
        styles = np.zeros(len(clean), np.int64)
        for rule in repair.RULES:
            n, w = repair._count(clean, dirty, styles, 1, rule)
            group = n.sum(axis=(0, 1), dtype=np.int32)
            p = repair._predict(dirty[:2], styles[:2], rule, group, group, n, w)
            result = repair._decide(dirty[:2], p)
            np.testing.assert_array_equal(result[:, 16, 16], [0, 0])
            if rule == "surrounding":
                np.testing.assert_array_equal(result[:, 6, 6], [1, 0])
            else:
                self.assertEqual(p[0, 6, 6], p[1, 6, 6])
                self.assertEqual(result[0, 6, 6], result[1, 6, 6])

    def test_frozen_tables_against_reverse_scalar_replay(self):
        clean = (np.random.default_rng(760).random((10, 3, 28, 28)) < .22).astype(np.uint8)
        labels = np.tile([0, 1, 0], (10, 1))
        damaged = np.stack([repair.damage(p, 152100+i) for i, p in enumerate(clean)])
        pages = damaged[:, :1].copy()
        styles = labels[:, :1]
        original = pages.copy()
        with TemporaryDirectory() as root:
            folder = Path(root)/"tables"
            with patch.object(repair, "damage", wraps=repair.damage) as damage:
                repair.fit(folder, clean, labels, 2, 152100)
                self.assertEqual(damage.call_count, 10)
            with self.assertRaises(FileExistsError):
                repair.fit(folder, clean, labels, 2, 152100)
            actual = repair.apply(folder, pages, styles)
            self.assertEqual(actual.shape, (2, 2, 10, 1, 28, 28))
            self.assertEqual(actual.dtype, np.uint8)
            np.testing.assert_array_equal(actual, repair.apply(folder, pages, styles))
            np.testing.assert_array_equal(original, pages)
            with np.load(folder/"counts.npz", allow_pickle=False) as saved:
                tallies, digests = saved["counts"], saved["digests"]
            for r, rule in enumerate(repair.RULES):
                counts = _learn(clean, damaged, labels, rule)
                pooled = tallies[r].sum(axis=0, dtype=np.int32)
                for a in range(10):
                    n, w = repair._load(folder, rule, a, 2, digests[r, a])
                    page = pages[a, 0]
                    for step in range(2):
                        expected, revised = _pass(page, a, styles[a, 0], counts, rule)
                        p = repair._predict(page[None], styles[a], rule, pooled, tallies[r, a], n, w)
                        self.assertEqual(p.dtype, np.float64)
                        np.testing.assert_array_equal(expected, p[0])
                        np.testing.assert_array_equal(revised, actual[r, step, a, 0])
                        page = revised
                    del n, w
            target = folder/"surrounding-0-13.npy"
            with target.open("r+b") as f:
                f.seek(-1, 2)
                last = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([last ^ 1]))
            with self.assertRaisesRegex(ValueError, "frozen repair table changed"):
                repair.apply(folder, pages, styles)

    def test_reject_bad_pixels_or_nonlocal_style(self):
        clean = np.zeros((10, 2, 28, 28), np.uint8)
        with self.assertRaises(ValueError):
            repair.damage(clean[0]+2, 17)
        with self.assertRaises(ValueError):
            repair.damage(clean[0, :, :-1], 17)
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                repair.fit(Path(root)/"tables", clean, np.ones((10, 2), np.int32), 1, 12)
