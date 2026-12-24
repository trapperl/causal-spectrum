"""118. Check the two-board certificates against actual arrival patterns."""
from collections import Counter
from itertools import product
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import scope_coloring as planner
import stencil_world as world


N = world.N


def _translations(p, q):
    y, x = np.indices((N, N))
    return np.stack([(((y+dy) % N)*N+(x+dx) % N).ravel() for dy, dx in (p, q)], axis=1)


def _fixture(options, groups):
    labels = np.zeros((N*N, 2), int)
    rows = []
    for group in groups:
        labels[list(group), 1] = 1
        for j, i in enumerate(group[1:], 1):
            rows.append(((1 << group[0]) | (1 << i), j % 2))
    return SimpleNamespace(labels=labels, rows=rows, targets=np.stack([options, options]))


def _exhaust(belief, groups, panels):
    """Enumerate group orientations and count equivalence classes by arrivals."""
    choices = [{i: v ^ (j % 2) for g, v in zip(groups, bits) for j, i in enumerate(g)}
               for bits in product((0, 1), repeat=len(groups))]
    events = [() for _ in choices]
    residual = []
    for bit, x in panels:
        origins = np.flatnonzero(x)
        for j, assignment in enumerate(choices):
            proposals = Counter(belief.targets[bit, i, assignment[i]] for i in origins)
            arrived = frozenset(k for k, n in proposals.items() if n == 1 and not x.flat[k])
            events[j] += (arrived,)
        matches = [a for a, e in zip(choices, events) if e == events[0]]
        varying = sum(any(a[i] != matches[0][i] for a in matches) for i in matches[0])
        assert len(matches) == 1 << (len(matches).bit_length()-1)
        residual.append([len(matches).bit_length()-1, varying])
    return residual


class Coloring(TestCase):
    def test_all_translation_pairs_and_widths(self):
        counts = planner.finite_check()
        self.assertEqual(counts, {'1': 7560, '2': 3766, '4': 1792, '8': 910})
        self.assertEqual(sum(counts.values()), len(world.OFFSETS)*(len(world.OFFSETS)-1)//2)
        self.assertEqual(sum(counts.values()), 14028)

    def test_full_torus_readback_in_both_axes(self):
        rng = np.random.default_rng(1181)
        groups = tuple((i,) for i in range(N*N))
        sites = np.arange(N*N)
        for axis in (0, 1):
            for width in (1, 2, 4, 8):
                p, q = (-4, 1), (-4+width, 1)
                if axis:
                    p, q = p[::-1], q[::-1]
                options = _translations(p, q)
                belief = _fixture(options, groups)
                panels, proof = planner.design(belief, groups)
                self.assertEqual(proof, dict(kind='stripes', axis=axis, width=width))
                self.assertEqual(planner.forecast(belief, panels)[-1], [0, 0])
                np.testing.assert_array_equal(panels[0][1]+panels[1][1], np.ones((N, N)))
                layout = rng.integers(2, size=(N, N), dtype='u1')
                inferred = np.full(sites.size, -1)
                for _, x in panels:
                    selected = np.flatnonzero(x)
                    targets = options[selected]
                    self.assertEqual(len(np.unique(targets)), sites.size)
                    self.assertTrue((x.ravel()[targets].sum(1) == 1).all())
                    y = world.step(x, layout, (p, q))
                    # One target was blocked. A move selects the other target.
                    blocked = x.ravel()[targets].argmax(1)
                    inferred[selected] = blocked ^ (y.ravel()[selected] == 0)
                np.testing.assert_array_equal(inferred, layout.ravel())

    def test_sparse_seam_reversed_pairs_and_connected_guesses(self):
        options = _translations((0, -1), (0, 1))
        options[1::2] = options[1::2, ::-1]
        groups = ((0, 64, 105), (1,), (2,), (46,), (47, 49))
        belief = _fixture(options, groups)
        panels, proof = planner.design(belief, groups)
        self.assertEqual(proof['kind'], 'stripes')
        self.assertEqual(sorted(i for _, x in panels for i in np.flatnonzero(x)),
                         [c[0] for c in groups])
        self.assertEqual(planner.forecast(belief, panels), _exhaust(belief, groups, panels))
        self.assertEqual(planner.forecast(belief, panels)[-1], [0, 0])
        shuffled = planner.shuffle(panels, np.random.default_rng(1182))
        self.assertEqual([(b, x.sum()) for b, x in panels], [(b, x.sum()) for b, x in shuffled])
        np.testing.assert_array_equal(sum(x for _, x in panels), sum(x for _, x in shuffled))
        self.assertEqual(planner.forecast(belief, shuffled), _exhaust(belief, groups, shuffled))
        with self.assertRaises(ValueError):
            planner.shuffle([panels[0], panels[0]], np.random.default_rng(1))

    def test_done_and_single_board(self):
        options = _translations((0, -1), (0, 1))
        self.assertEqual(planner.design(_fixture(options, ()), ()), ([], dict(kind='done')))
        groups = ((0, 5), (8,))
        belief = _fixture(options, groups)
        panels, proof = planner.design(belief, groups)
        self.assertEqual(proof['kind'], 'single')
        self.assertEqual(planner.forecast(belief, panels), [[0, 0]])
        self.assertEqual(_exhaust(belief, groups, panels), [[0, 0]])

    def test_mixed_in_window_pairs(self):
        options = _translations((0, -1), (0, 1))
        options[48] = [49, 96]
        groups = ((0,), (1,), (47,), (48,))
        belief = _fixture(options, groups)
        panels, proof = planner.design(belief, groups)
        self.assertEqual(proof['kind'], 'mixed')
        self.assertEqual(planner.forecast(belief, panels), _exhaust(belief, groups, panels))
        self.assertEqual(planner.forecast(belief, panels)[-1], [0, 0])

    def test_odd_orbit_outside_window_cannot_be_certified(self):
        # Each of the three origins could move to either of the other two.
        # With two boards at least one pair must share a board.
        p, q = (0, -16), (0, 16)
        self.assertIsNone(planner.stripe(p, q))
        groups = ((0,), (16,), (32,))
        belief = _fixture(_translations(p, q), groups)
        panels, proof = planner.design(belief, groups)
        self.assertEqual(proof['kind'], 'mixed')
        predicted = planner.forecast(belief, panels)
        self.assertEqual(predicted, _exhaust(belief, groups, panels))
        self.assertGreater(predicted[-1][0], 0)
