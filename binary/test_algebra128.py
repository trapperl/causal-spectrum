from collections import defaultdict
from itertools import product
import unittest

import numpy as np

import algebra128 as algebra
import world126 as world


def pairings():
    """Enumerate the two constants and every six-row or six-column band."""
    yield np.zeros((12, 12), 'u1')
    yield np.ones((12, 12), 'u1')
    for start in range(12):
        rows = np.zeros((12, 12), 'u1')
        rows[(np.arange(6) + start) % 12] = 1
        yield rows
        yield rows.T


def move(origins, links, bit):
    """Direct proposals and counts, independent of both solver and scorer."""
    result = set(origins)
    proposals = defaultdict(list)
    for r, c in origins:
        d = 2*int(links[r, c, bit]) - 1
        target = ((r + d) % 12, c) if bit else (r, (c + d) % 12)
        proposals[target].append((r, c))
    for target, sources in proposals.items():
        if len(sources) == 1 and target not in origins:
            result.remove(sources[0])
            result.add(target)
    return tuple(sorted(result))


def paint(context, k, sites):
    for r, c in sites:
        context[r, c, k] = 1


class Algebra(unittest.TestCase):
    def test_all_pairings_and_empty_evidence(self):
        result = algebra.solve(np.zeros((12, 12, 12), 'u1'))
        self.assertEqual((result.n_masks, result.free), (26, 144))
        self.assertTrue((result.fixed == -1).all())
        self.assertFalse(result.decode(np.full((12, 12, 2), .5)).any())
        base = np.random.default_rng(128345).integers(2, size=(12, 12), dtype='u1')
        for mask in pairings():
            target = np.stack((base, base ^ mask), axis=-1)
            np.testing.assert_array_equal(result.decode(target), target)

    def test_exhaustive_crossing_panels(self):
        # Two paths with blocked ends, sharing one origin. Enumerate every
        # base assignment on the seven origins under all 26 pairings.
        panels = ([(0, i) for i in (11, 0, 2, 3)], [(i, 0) for i in (11, 0, 2, 3)])
        sites = tuple(zip(*sorted(set(panels[0] + panels[1]))))
        n = len(sites[0])
        outcomes = defaultdict(list)
        for k, mask in enumerate(pairings()):
            for values in product((0, 1), repeat=n):
                base = np.zeros((12, 12), 'u1')
                base[sites] = values
                links = np.stack((base, base ^ mask), axis=-1)
                key = tuple(move(panel, links, b) for b, panel in enumerate(panels))
                outcomes[key].append((k, links[sites]))
        self.assertEqual(sum(map(len, outcomes.values())), 26*2**7)
        rng = np.random.default_rng(128784)
        for replies, answers in outcomes.items():
            context = np.zeros((12, 12, 12), 'u1')
            for b in (0, 1):
                paint(context, 4*b, panels[b])
                paint(context, 4*b+1, replies[b])
            result = algebra.solve(context)
            masks = {k for k, _ in answers}
            self.assertEqual(result.n_masks, len(masks))
            self.assertEqual(len(answers)*2**(144-n), len(masks)*2**result.free)
            maps = np.stack([a for _, a in answers])
            expected = np.full((12, 12, 2), -1, 'i1')
            certain = (maps == maps[0]).all(axis=0)
            expected[sites] = np.where(certain, maps[0].astype('i1'), -1)
            np.testing.assert_array_equal(result.fixed, expected)

            # Ignore unused sites. Compare to the best of all feasible
            # assignments, including ties across unobserved mask positions.
            p = np.full((12, 12, 2), .5)
            p[sites] = rng.uniform(.05, .95, size=(n, 2))
            weights = np.log(p[sites] / (1 - p[sites]))
            best = (maps * weights).sum((1, 2)).max()
            chosen = result.decode(p)
            self.assertAlmostEqual((chosen[sites] * weights).sum(), best)
            for b in (0, 1):
                self.assertEqual(move(panels[b], chosen, b), replies[b])

    def test_conflicts_and_invalid_input(self):
        bad = np.zeros((12, 12, 12), 'u1')
        bad[0, 0, 1] = 1
        with self.assertRaises(ValueError):
            algebra.solve(bad)
        # One grain observed to go both ways under the same command.
        bad[0, 0, 1] = 0
        bad[0, 0, [0, 2]] = bad[0, 1, 1] = bad[0, 11, 3] = 1
        with self.assertRaises(ValueError):
            algebra.solve(bad)
        bad[0, 11, 3] = 0  # departed with no possible landing
        with self.assertRaises(ValueError):
            algebra.solve(bad)
        with self.assertRaises(ValueError):
            algebra.solve(bad * 2)
        clean = algebra.solve(bad * 0)
        for p in (np.zeros(288), np.full((12, 12, 2), np.nan), np.full((12, 12, 2), 1.1)):
            with self.assertRaises(ValueError):
                clean.decode(p)

    def test_unsupported_pairing(self):
        # The corner's pairing differs from one site in its row and one
        # in its column. No constant, row-only or column-only mask fits.
        origins = [(0, 0), (0, 4), (4, 0)]
        links = np.zeros((12, 12, 2), 'u1')
        links[0, 0, 1] = 1
        context = np.zeros((12, 12, 12), 'u1')
        for b in (0, 1):
            paint(context, 4*b, origins)
            paint(context, 4*b+1, move(origins, links, b))
        with self.assertRaisesRegex(ValueError, 'No pairing'):
            algebra.solve(context)

    def test_replay_on_both_world_families(self):
        rng = np.random.default_rng(128385)
        batch = 32
        for regional in (False, True):
            labels = world._hidden(rng, batch, regional)
            inputs = world._panels(rng, batch, 5)
            context = np.zeros((batch, 12, 12, 12), 'u1')
            for j, k in enumerate((0, 2, 4, 6)):
                context[..., k] = inputs[:, j]
                context[..., k+1] = world.step(inputs[:, j], labels, j//2)
            for extra in (None, 0, 1):
                evidence = context.copy()
                if extra is not None:
                    k = 8 + 2*extra
                    evidence[..., k] = inputs[:, 4]
                    evidence[..., k+1] = world.step(inputs[:, 4], labels, extra)
                solved = [algebra.solve(c) for c in evidence]
                fixed = np.stack([s.fixed for s in solved])
                self.assertTrue(((fixed == -1) | (fixed == labels)).all())
                maps = np.stack([s.decode(rng.random((12, 12, 2))) for s in solved])
                self.assertEqual(maps.dtype, np.uint8)
                for k, b in ((0, 0), (2, 0), (4, 1), (6, 1), (8, 0), (10, 1)):
                    replay = world.step(evidence[..., k], maps, b)
                    np.testing.assert_array_equal(replay, evidence[..., k+1])


if __name__ == '__main__':
    unittest.main()
