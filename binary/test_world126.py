"""126. CPU checks with synthetic boards and the smoke stream only."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import scope_design
import world126 as world


N = world.N


def _neighbor(i, j, bit, direction):
    return ((i+bit*direction) % N, (j+(1-bit)*direction) % N)


def _reference(x, labels, bit):
    """Loop over explicit intentions. Check occupancy before applying any move."""
    proposed = defaultdict(list)
    for i, j in zip(*np.nonzero(x), strict=True):
        dest = _neighbor(i, j, bit, 1 if labels[i, j, bit] else -1)
        if not x[dest]:
            proposed[dest].append((i, j))
    y = x.copy()
    for dest, origins in proposed.items():
        if len(origins) == 1:
            y[origins[0]], y[dest] = 0, 1
    return y


def _private(x, bit):
    """All origins that could be identified by a private empty destination."""
    possible = defaultdict(set)
    for i, j in zip(*np.nonzero(x), strict=True):
        for d in (-1, 1):
            dest = _neighbor(i, j, bit, d)
            if not x[dest]:
                possible[dest].add((i, j))
    return {next(iter(s)) for s in possible.values() if len(s) == 1}


class World(TestCase):
    def test_all_local_patterns_across_the_seam(self):
        # For each direction enumerate all 3^5 radius-two neighborhoods.
        # Each site is empty or occupied by a left/right (up/down) sender.
        cases = np.array(list(product(range(3), repeat=5)), dtype='u1')
        for b in (0, 1):
            x = np.zeros((len(cases), N, N), 'u1')
            labels = np.zeros((*x.shape, 2), 'u1')
            for k in range(5):
                i, j = _neighbor(0, 0, b, k-2)
                x[:, i, j] = cases[:, k] != 0
                labels[:, i, j, b] = cases[:, k] == 2
            ref = np.stack([_reference(z, l, b) for z, l in zip(x, labels, strict=True)])
            np.testing.assert_array_equal(world.step(x, labels, b), ref)
            np.testing.assert_array_equal(world.predict(x, labels, b), ref)
            np.testing.assert_array_equal(ref.sum((1, 2)), x.sum((1, 2)))
            known = world.readable(x, b)[:, 0, 0]
            expected = [(0, 0) in _private(z, b) for z in x]
            np.testing.assert_array_equal(known, expected)

    def test_direct_110_graph_on_periodic_tiles(self):
        # The older interpreter uses a 48x48 board. Tiling the 12x12 inputs
        # gives the same neighborhoods, including wraparound destinations.
        e = world.episode('smoke', 1, 5)
        x = np.concatenate([e.start, np.ones_like(e.start[:1]), np.zeros_like(e.start[:1])])
        labels = np.concatenate([e.labels, e.labels[:2]])
        graph = scope_design.frozen()
        for b in (0, 1):
            shifts = ((-1, 0), (1, 0)) if b else ((0, -1), (0, 1))
            forecast = world.predict(x, labels, b)
            for z, l, y in zip(x, labels, forecast, strict=True):
                tiled = np.tile(z, (4, 4))
                idx = scope_design.indices(shifts, np.tile(l[..., b], (4, 4)))
                actual = scope_design.predict(graph, tiled, idx, b)
                np.testing.assert_array_equal(actual, np.tile(y, (4, 4)))
                np.testing.assert_array_equal(y, _reference(z, l, b))

    def test_observation_channels_and_random_panels(self):
        self.assertEqual(len(set(world.SPLITS.values())), len(world.SPLITS))
        e, same, other = [world.episode('smoke', k, 8) for k in (2, 2, 3)]
        for array in ('context', 'panels', 'labels', 'start', 'commands'):
            np.testing.assert_array_equal(getattr(e, array), getattr(same, array))
            self.assertFalse(np.array_equal(getattr(e, array), getattr(other, array)))
        self.assertEqual(e.context.shape, (8, N, N, 12))
        self.assertEqual(e.panels.shape, (8, 8, N, N))
        self.assertFalse(e.context[..., 8:].any())
        for x in (e.start, e.panels, e.context[..., :8].transpose(0, 3, 1, 2)):
            self.assertEqual(x.dtype, np.uint8)
            self.assertTrue((x <= 1).all())
            np.testing.assert_array_equal(x.sum((-1, -2)), world.GRAINS)
        for c, labels in zip(e.context, e.labels, strict=True):
            for k in range(4):
                expected = _reference(c[..., 2*k], labels, k//2)
                np.testing.assert_array_equal(c[..., 2*k+1], expected)
        draws = world.random_choice('smoke', 2, 256)
        np.testing.assert_array_equal(draws, world.random_choice('smoke', 2, 256))
        self.assertEqual(set(draws), set(range(8)))

    def test_choose_only_from_geometry_and_beliefs(self):
        e = world.episode('smoke', 4, 12)
        p = np.random.default_rng(42).random(e.labels.shape)
        with patch.object(world, 'step', side_effect=AssertionError('Opened a reply')):
            chosen = world.choose(e.context, e.panels, p)
            flat = world.choose(e.context, e.panels, np.full_like(p, .5))
        np.testing.assert_array_equal(flat['coverage'], flat['active'])
        for i, panels in enumerate(e.panels):
            ranks = []
            for j, panel in enumerate(panels):
                b = j//4
                seen = _private(e.context[i, ..., 4*b], b) | _private(e.context[i, ..., 4*b+2], b)
                new = _private(panel, b)-seen
                vals = [p[i, y, x, b] for y, x in new]
                ranks.append((len(new), sum(v*(1-v) for v in vals)))
            self.assertEqual(chosen['coverage'][i], np.argmax([k for k, _ in ranks]))
            self.assertEqual(chosen['active'][i], np.argmax([v for _, v in ranks]))
        self.assertTrue((chosen['active'] != chosen['coverage']).any())
        for bad in (-.1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                world.choose(e.context, e.panels, np.full_like(p, bad))
            with self.assertRaises(ValueError):
                world.score(e, np.full_like(p, bad))

    def test_reveal_sees_one_panel_per_world_and_training_mixes(self):
        e = world.episode('smoke', 5, 8)
        choice = np.arange(8)
        expected = e.context.copy()
        for i in choice:
            b = i//4
            x = e.panels[i, i]
            expected[i, ..., 8+2*b] = x
            expected[i, ..., 9+2*b] = _reference(x, e.labels[i], b)
        with patch.object(world, 'step', wraps=world.step) as step:
            data = world.reveal(e, choice)
            self.assertEqual(sum(len(c.args[0]) for c in step.call_args_list), len(choice))
        np.testing.assert_array_equal(data, expected)
        self.assertFalse(e.context[..., 8:].any())
        unused = e.panels.copy()
        unused[~np.eye(8, dtype=bool)] = 0
        np.testing.assert_array_equal(world.reveal(replace(e, panels=unused), choice), expected)
        for bad in (choice[:-1], choice-1, choice+1):
            with self.assertRaises(ValueError):
                world.reveal(e, bad)
        data, labels = world.training('smoke', 5, 8)
        asked = world.reveal(e, world.random_choice('smoke', 5, 8))
        np.testing.assert_array_equal(labels, e.labels)
        np.testing.assert_array_equal(data[::2], e.context[::2])
        np.testing.assert_array_equal(data[1::2], asked[1::2])

    def test_path_requires_every_step_not_just_endpoint(self):
        e = world.episode('smoke', 6, 8)
        for key, value in world.score(e, e.labels.astype(float)).items():
            np.testing.assert_array_equal(value, 0 if key == 'brier' else 1)
        # Opposite moves at the origin, then both return there every second step.
        x = np.zeros((1, N, N), 'u1')
        x[0, 0, 0] = 1
        labels = np.zeros((*x.shape, 2), 'u1')
        labels[0, 0, -1, 0] = 1
        guess = labels.copy()
        guess[0, 0, 0, 0] = 1
        twin = replace(world.episode('smoke', 6, 1), start=x, labels=labels,
                       commands=np.zeros((1, world.STEPS), 'u1'))
        scores = world.score(twin, guess.astype(float))
        for k, v in dict(endpoint=1, path=0, both=0, motion=3/5,
                         links=1-1/(2*N*N), brier=1/(2*N*N)).items():
            self.assertAlmostEqual(scores[k][0], v)
