"""133. Independent propagation checks on practice worlds and sparse fixtures."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

import reference129
from spread133 import measure, measure_reference
import world129 as world


def move(board, labels, bit):
    """Direct proposals on sets of occupied coordinates, without graph code."""
    arrivals = {}
    for y, x in board:
        delta = 1 if labels[y, x, bit] else -1
        dest = ((y + bit*delta) % 24, (x + (1-bit)*delta) % 24)
        if dest not in board:
            arrivals.setdefault(dest, []).append((y, x))
    after = board.copy()
    for dest, sources in arrivals.items():
        if len(sources) == 1:
            after.remove(sources[0])
            after.add(dest)
    return after


class Spread(TestCase):
    def setUp(self):
        self.e = world.episode('smoke', 33, 1)
        self.e.start[:] = False
        self.e.start[0, 0, 0] = True
        self.e.commands[:] = 0
        self.e.labels[:] = True

    def test_reference_and_counts(self):
        e = world.episode('stress', 7, 3)
        maps = np.stack((e.labels, ~e.labels, np.roll(e.labels, 1, axis=2)), axis=1)
        score = measure(e, maps)
        ref = reference129.rollouts(e.start[:, None], e.commands[:, None], e.labels, maps)
        np.testing.assert_array_equal(score['errors'], ref['errors'][..., 0])
        np.testing.assert_array_equal(score['curve'][..., -1], ref['last'][..., 0])
        for key, array in score.items():
            self.assertEqual(array.shape, (3, 3, 16) if key == 'curve' else (3, 3))
            self.assertEqual(array.dtype.kind, 'i')
            self.assertTrue((array >= 0).all())
            np.testing.assert_array_equal(array[:, 0], 0)
        for j in range(3):
            truth = forecast = set(zip(*np.nonzero(e.start[j])))
            previous = set()
            counts = dict(new=0, persistent=0, resolved=0, propagated=0, canceled=0, direct=0)
            for t, bit in enumerate(e.commands[j]):
                estimate = maps[j, 2]
                forecast = move(forecast, estimate, bit)
                replay = move(truth, estimate, bit)
                truth = move(truth, e.labels[j], bit)
                miss, single = truth ^ forecast, truth ^ replay
                self.assertEqual(score['curve'][j, 2, t], len(miss))
                counts['new'] += len(miss - previous)
                counts['persistent'] += len(miss & previous)
                counts['resolved'] += len(previous - miss)
                counts['propagated'] += len(miss - single)
                counts['canceled'] += len(single - miss)
                counts['direct'] += len(single)
                previous = miss
            for key, expected in counts.items():
                self.assertEqual(score[key][j, 2], expected)

    def test_spatial_pairs_across_both_seams(self):
        maps = np.repeat(self.e.labels[:, None], 3, axis=1)
        maps[0, 0, 0, 0, :] = False
        maps[0, 0, 0, -1, 0] = False
        maps[0, 0, -1, 0, 1] = False
        maps[0, 0, -1, -1, 1] = False
        maps[0, 1] = False
        maps[0, 2, 10, 10, 1] = False
        z = measure(self.e, maps)
        np.testing.assert_array_equal(z['link_errors'], [[5, 1152, 1]])
        np.testing.assert_array_equal(z['wrong_sites'], [[4, 576, 1]])
        np.testing.assert_array_equal(z['wrong_pairs'], [[4, 1152, 0]])
        self.assertEqual(z['first_bad'][0, 2], 0)

    def test_packed_graph_exact_on_all_metrics(self):
        rng = np.random.default_rng(133090)
        for split in ('smoke', 'stress'):
            e = world.episode(split, 9, 32)
            maps = e.labels[:, None] ^ (rng.random((32, 11, 24, 24, 2)) < .03)
            maps[:, 0] = e.labels
            maps[:, 1] = ~e.labels
            for subset in (maps, maps[:, ::3], maps[:, -1:]):
                got = measure(e, subset)
                expected = measure_reference(e, subset)
                self.assertEqual(got.keys(), expected.keys())
                for key in expected:
                    np.testing.assert_array_equal(got[key], expected[key])

    def test_separate_then_rejoin(self):
        # On even steps both particles return to x=0. A single step from the
        # actual state x=1 would err on those same steps, so it is canceled.
        self.e.labels[0, 0, 1, 0] = False
        maps = np.ones_like(self.e.labels[:, None])
        maps[0, 0, 0, 0, 0] = False
        z = measure(self.e, maps)
        np.testing.assert_array_equal(z['curve'][0, 0], [2, 0]*8)
        for key, count in dict(errors=16, new=16, resolved=16, persistent=0,
                               rejoined=8, direct=32, canceled=16, propagated=0).items():
            self.assertEqual(z[key].item(), count)

    def test_one_error_then_only_propagation(self):
        self.e.commands[:] = 1
        self.e.commands[0, 4] = 0
        maps = self.e.labels[:, None].copy()
        maps[0, 0, 4, 0, 0] = False
        z = measure(self.e, maps)
        np.testing.assert_array_equal(z['curve'][0, 0], [0]*4 + [2]*12)
        for key, count in dict(first_bad=5, rejoined=0, direct=2, canceled=0,
                               propagated=22, new=24, resolved=22, persistent=0).items():
            self.assertEqual(z[key].item(), count)

    def test_reject_invalid_arrays(self):
        maps = self.e.labels[:, None]
        for bad in (maps[:, 0], maps[:, :0], maps.astype('u1'), maps[..., :1]):
            with self.assertRaises(ValueError):
                measure(self.e, bad)
        for change in (dict(labels=self.e.labels[..., 0]), dict(start=self.e.start[:, :1]),
                       dict(commands=self.e.commands+2), dict(commands=self.e.commands[:, :1])):
            with self.assertRaises(ValueError):
                measure(replace(self.e, **change), maps)
