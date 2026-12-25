"""135. Practice-only tests of pairing, geometry and substream isolation."""
from unittest import TestCase

import numpy as np

import world135 as w


class Worlds(TestCase):
    def test_matching(self):
        a, pa, ma = w.inputs('dust', 0)
        b, pb, mb = w.inputs('block', 0)
        for name in ('boards', 'bits', 'start', 'commands'):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        np.testing.assert_array_equal(a.labels[..., 0], b.labels[..., 0])
        np.testing.assert_array_equal(a.labels[..., 1] ^ ma, b.labels[..., 1] ^ mb)
        self.assertTrue((ma != mb).any((1, 2)).all())
        for x, y in zip(pa, pb, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(pa[0].shape, (32, 32, 24, 24))
        self.assertEqual(pa[1].shape, (32, 32, 16))
        self.assertFalse(np.array_equal(pa[0][:, 0], a.start))

    def test_exception_counts_and_sign(self):
        for split, expected in [('spot', 1), ('dust', 36), ('block', 36)]:
            episode, _, mask = w.inputs(split, 1, batch=7)
            self.assertEqual(mask.shape, (7, 24, 24))
            self.assertEqual(mask.dtype, np.bool_)
            np.testing.assert_array_equal(mask.sum((1, 2)), expected)
            normal = episode.labels[..., 0] ^ episode.labels[..., 1] ^ mask
            self.assertTrue((normal == normal[:, :1, :1]).all())

    def test_seams_and_translations(self):
        origins = np.array([[0, 0], [23, 20], [21, 23], [19, 0], [0, 23]])
        template = np.zeros((24, 24), bool)
        template[:6, :6] = True
        squares = w._patch(origins)
        for p, square in zip(origins, squares, strict=True):
            np.testing.assert_array_equal(square, np.roll(template, tuple(p), (0, 1)))

    def test_existing_generator(self):
        for split in ('pilot', 'stress'):
            e, p, mask = w.inputs(split, 3, batch=3)
            a, b, c, d = (np.random.default_rng([w.ROOTS[split], 3, j]) for j in range(4))
            self.assertIsNone(mask)
            expected = (w.world._hidden(a, 3, split == 'stress'), *w.world._boards(b, 3),
                        *w.world._forecasts(c, (3,)), *w.world._forecasts(d, (3, 32)))
            for x, y in zip((e.labels, e.boards, e.bits, e.start, e.commands, *p), expected, strict=True):
                np.testing.assert_array_equal(x, y)

    def test_bounds_and_seed_partition(self):
        self.assertTrue(set(map(w.ROOTS.get, w.PILOT)).isdisjoint(map(w.ROOTS.get, w.FINAL)))
        for names in (w.PILOT, w.FINAL):
            self.assertEqual(len(set(map(w.ROOTS.get, names))), 4)
            self.assertEqual(w.ROOTS[names[-2]], w.ROOTS[names[-1]])
        for args in [('invalid', 0), ('dust', -1), ('block', 4), ('pilot', 0, 0)]:
            with self.assertRaises(ValueError):
                w.inputs(*args)
