"""136. Geometry, stream separation and determinism using only practice roots."""
from unittest import TestCase

import numpy as np

import world136 as w


def exceptions(e):
    flip = e.labels[..., 0] ^ e.labels[..., 1]
    return flip ^ (flip.sum((1, 2), keepdims=True) > w.N*w.N//2)


def components(mask, diagonal):
    remaining = set(zip(*np.nonzero(mask)))
    sizes = []
    while remaining:
        todo = [remaining.pop()]
        size = 0
        while todo:
            y, x = todo.pop()
            size += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if diagonal or not dx*dy:
                        site = (y+dy) % w.N, (x+dx) % w.N
                        if site in remaining:
                            remaining.remove(site)
                            todo.append(site)
        sizes.append(size)
    return sizes


class Worlds(TestCase):
    def test_reproducible_and_separate_draws(self):
        for name in w.PILOT:
            e, p, code = w.inputs(name, 2, 7)
            v, q, alt = w.inputs(name, 2, 7)
            a, b, c, d = (np.random.default_rng([w.ROOTS[name], 2, j]) for j in range(4))
            base = w.world._smooth(a, 7)
            sign = a.integers(2, size=(7, 1, 1)).astype(bool)
            labels = np.stack((base, base ^ sign ^ exceptions(e)), axis=-1)
            expected = (labels, *w.world._boards(b, 7), *w.world._forecasts(c, (7,)),
                        *w.world._forecasts(d, (7, 32)))
            actual = (e.labels, e.boards, e.bits, e.start, e.commands, *p)
            repeated = (v.labels, v.boards, v.bits, v.start, v.commands, *q)
            for x, y, z in zip(expected, actual, repeated, strict=True):
                np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(y, z)
            np.testing.assert_array_equal(code, alt)
            self.assertEqual(code.shape, (7,))
            self.assertEqual(code.dtype.kind, 'i')

    def test_practice_counts(self):
        allowed = {'scattered': {1, 9, 16, 25, 36, 49, 64}, 'square': {4, 9, 16, 25, 36, 49},
                   'multiple': {8, 16, 24, 36, 48}}
        kinds = set()
        for i in range(4):
            e, _, code = w.inputs('practice', i)
            for c, mask in zip(code, exceptions(e), strict=True):
                name = w.KINDS[c]
                kinds.add(name)
                self.assertIn(int(mask.sum()), allowed[name])
                if name == 'square':
                    self.assertEqual(int(mask.any(0).sum())**2, int(mask.sum()))
                    self.assertEqual(int(mask.any(1).sum())**2, int(mask.sum()))
        self.assertEqual(kinds, set(allowed))

    def test_stress_geometry(self):
        orientations = set()
        kinds = set()
        for i in range(4):
            e, _, code = w.inputs('stress', i)
            for c, mask in zip(code, exceptions(e), strict=True):
                name = w.KINDS[c]
                kinds.add(name)
                self.assertEqual(int(mask.sum()), 36)
                if name == 'band':
                    orientations.add((int(mask.any(1).sum()), int(mask.any(0).sum())))
                if name == 'four':
                    self.assertEqual(components(mask, True), [9]*4)
                    # Each isolated square has one top-left site.
                    starts = mask & ~np.roll(mask, 1, 0) & ~np.roll(mask, 1, 1)
                    self.assertEqual(int(starts.sum()), 4)
                    for y, x in zip(*np.nonzero(starts)):
                        self.assertTrue(np.roll(mask, (-y, -x), (0, 1))[:3, :3].all())
                if name == 'irregular':
                    self.assertEqual(components(mask, False), [36])
        self.assertEqual(kinds, {'band', 'four', 'irregular'})
        self.assertEqual(orientations, {(2, 18), (18, 2)})

    def test_rectangle_wrap(self):
        top = np.array([23, 17, 21])
        left = np.array([22, 23, 19])
        height = np.array([2, 18, 6])
        width = np.array([18, 2, 6])
        for actual, y, x, h, d in zip(w._rectangles(top, left, height, width),
                                       top, left, height, width, strict=True):
            template = np.zeros_like(actual)
            template[:h, :d] = True
            np.testing.assert_array_equal(actual, np.roll(template, (y, x), (0, 1)))

    def test_partition_and_invalid_draws(self):
        self.assertEqual(len(set(w.ROOTS.values())), 9)
        self.assertEqual(w.BATCHES[w.TRAIN]*w.BATCH, 8192)
        self.assertEqual(sum(w.BATCHES[k]*w.BATCH for k in w.FINAL), 14336)
        for args in [('none', 0), ('practice', 4), ('stress', -1), ('practice', 0, 0),
                     ('practice', 0, 3.5), ('stress', 2.3)]:
            with self.assertRaises(ValueError):
                w.inputs(*args)
