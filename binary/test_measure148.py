"""Independent checks on the masked comparisons and the units of evidence."""

from itertools import combinations
import unittest

import numpy as np

from binary import measure148 as m


class Measures(unittest.TestCase):
    def test_ties_and_masks(self):
        source = np.zeros((8, 28, 28), np.uint8)
        source[0, 7, 14] = source[1, 7, 15] = 1
        fresh = np.zeros((4, 28, 28), np.uint8)
        fresh[0, 7, 16] = 1
        base = np.zeros((5, 28, 28), np.uint8)
        base[[0, 2, 3], 7, 14] = base[[1, 3], 7, 15] = 1
        flip = np.zeros((8, 4, 5, 28, 28), bool)
        flip[0, :, 0, 7, 17] = True      # closer wins once across four swaps
        flip[0, 2, 1, 7, 16] = True     # farther wins on drawing two
        flip[0, 0, 2, 7, 16] = True     # replacement disagrees
        flip[1, :, 2, 7, 14:16] = True  # originals disagree
        flip[1, :, 0, 6, 18] = True     # different tile
        r = m.regions(source, base, flip, source, fresh)
        self.assertEqual([r[k] for k in ('wins', 'losses', 'ties')], [1, 1, 1])
        self.assertEqual([r[k] for k in ('tile_pairs', 'nonblank', 'comparisons',
                                        'covered_draws', 'covered_draw_tiles')], [1, 4, 3, 3, 3])
        self.assertEqual(r['opportunities'], 3*(4*47-1))
        self.assertEqual((r['closer_changes'], r['farther_changes']), (4, 1))
        self.assertEqual(r['score'], 0)
        self.assertEqual(r['mismatched_draw_score'], 2/12)
        self.assertIsNone(m.regions(source*0, base, flip, source, fresh)['score'])

    def test_unused_templates_do_not_set_response_mask(self):
        real = np.zeros((8, 28, 28), np.uint8)
        real[1, 0, 2] = 1
        unused = real*0
        unused[0, 0, 0] = unused[1, 0, 1] = 1
        base = unused[:1]
        flip = np.zeros((8, 1, 1, 28, 28), bool)
        flip[0, 0, 0, 0, 0] = flip[1, 0, 0, 0, 2] = True
        r = m.regions(unused, base, flip, real, real[:1])
        self.assertEqual((r['score'], r['opportunities']), (1, 48))
        self.assertIsNone(r['mismatched_draw_score'])

    def test_random_comparisons_against_scalar_calculation(self):
        rng = np.random.default_rng(148)
        refs, real, new, base = [rng.integers(2, size=(n, 28, 28), dtype=np.uint8)
                                 for n in (8, 8, 2, 4)]
        flip = rng.random((8, 2, 4, 28, 28)) < .1
        for templates in (real, refs):
            r = m.regions(templates, base, flip, real, new)
            scores, off = [], []
            for y, x in np.ndindex(4, 4):
                cut = np.s_[..., y*7:y*7+7, x*7:x*7+7]
                t = templates[cut].astype(bool)
                for i, j in combinations(range(8), 2):
                    if not t[i].any() or t[i].sum() != t[j].sum() or np.array_equal(t[i], t[j]):
                        continue
                    same = (real[i][cut] == real[j][cut]) & (new[cut] == real[i][cut])
                    for k, image in enumerate(base[cut]):
                        a, b = [(image & slot).sum()/(image | slot).sum() for slot in (t[i], t[j])]
                        if a == b:
                            continue
                        first, second = (i, j) if a > b else (j, i)
                        for l in range(len(base)):
                            left = np.count_nonzero(flip[first, :, l][cut] & same)
                            right = np.count_nonzero(flip[second, :, l][cut] & same)
                            (scores if l == k else off).append(np.sign(left-right))
            self.assertEqual(r['comparisons'], len(scores))
            self.assertEqual(r['score'], np.mean(scores))
            self.assertEqual(r['mismatched_draw_score'], np.mean(off))
            self.assertEqual(r, m.regions(templates[::-1], base, flip[::-1], real[::-1], new))

    def test_equal_position_weights_and_order(self):
        x = np.zeros((8, 28, 28), np.uint8)
        x[0, 0, 0] = x[:4, 0, 1] = 1
        y = np.zeros((8, 1, 1, 28, 28), np.uint8)
        y[1:, 0, 0, 0, 0] = y[4:6, 0, 0, 0, 1] = 1
        r = m.contrast(x, y, check_order=True)
        self.assertEqual((r['positions'], r['difference']), (2, .75))
        y[0, 0, 0, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, 'ordering'):
            m.contrast(x, y, check_order=True)

    def test_distinct_regional_leaders_and_bad_position_control(self):
        source = np.zeros((8, 28, 28), np.uint8)
        source[0, 0, 0] = source[1, 0, 1] = 1
        fresh = source[2:3]
        base = source[:1].copy()
        base[0, 27, 27] = 1
        free = np.tile(base, (8, 1, 1, 1, 1))
        fixed = free.copy()
        free[0, 0, 0, 0, 2] = free[2, 0, 0, 27, 26] = 1
        row = m.compare(source, fresh, source, base, free, fixed, base, fixed)
        self.assertEqual(row['free']['leader_histogram'][2], 1)
        self.assertEqual((row['free_only'], row['both'], row['fixed_only']), (2, 0, 0))
        with self.assertRaisesRegex(ValueError, 'position-only'):
            m.compare(source, fresh, source, base, free, fixed, base, free)

    def test_animal_signs_and_coverage(self):
        self.assertEqual(m._direction([1]*9+[-1])['sign_p'], 22/1024)
        self.assertTrue(m._direction([1]*9+[0])['supported'])
        for a in ([1]*9+[None], [1]*8+[-1]*2, [.01]*9+[-1], [0]*10, [None]*10):
            self.assertFalse(m._direction(a)['supported'])
        def region(n, w):
            return dict(comparisons=n, wins=w, losses=0)
        self.assertEqual(m._gap(dict(regions=region(3, 1), unused_regions=region(9, 3))), 0)


if __name__ == '__main__':
    unittest.main()
