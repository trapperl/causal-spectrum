from collections import defaultdict
from itertools import product
from unittest import TestCase

import numpy as np

from scope_components import partition, readout
import scope_observe as prior
import scope_parity as parity


class Components(TestCase):
    def test_every_signed_system_on_three_sites(self):
        # Each unary or pair relation may be absent, even or odd.
        for rules in product((None, 0, 1), repeat=6):
            rows = [(mask, value) for mask, value in enumerate(rules, 1) if value is not None]
            valid = [x for x in range(8)
                     if all((x & mask).bit_count() % 2 == v for mask, v in rows)]
            if not valid:
                with self.assertRaises(ValueError):
                    partition(rows, range(3))
                continue
            # Group by which assignments flip each bit relative to the first.
            signatures = defaultdict(list)
            for i in range(3):
                flips = tuple((x ^ valid[0]) >> i & 1 for x in valid)
                if any(flips):
                    signatures[flips].append(i)
            groups = partition(rows[::-1], [2, 1, 0])
            self.assertEqual(groups, tuple(map(tuple, signatures.values())))
            self.assertEqual(len(valid), 1 << len(groups))

    def test_sparse_sites_and_invalid_equations(self):
        rows = [(0, 0), ((1 << 2303) | 4, 1), (1, 0)]
        self.assertEqual(partition(rows, [2303, 2, 0, 56]), ((2, 2303), (56,)))
        self.assertEqual(partition([], []), ())
        for row in [(0, 1), (1, 2), (7, 1), (1 << 5, 1), (-1, 0)]:
            with self.assertRaises(ValueError):
                partition([row], [0, 1, 2])

    def test_shared_readouts(self):
        choices = np.array([[3, 4], [3, 4], [3, 4], [0, 2], [0, 1]])
        groups = ((0, 1), (2,))
        self.assertEqual(readout(groups, choices, []), (0, 0))
        self.assertEqual(readout(groups, choices, [0]), (1, 2))
        self.assertEqual(readout(groups, choices, [0, 1]), (0, 0))
        self.assertEqual(readout(groups, choices, [0, 2]), (1, 0))
        self.assertEqual(readout(groups, choices, [0, 1, 2]), (0, 0))
        with self.assertRaises(ValueError):
            readout(groups, choices, [0, 0])
        with self.assertRaises(ValueError):
            readout(groups, choices, [3])
        # Blocking one possible landing of grain 0 still allows grain 2
        # to anchor both groups through a shared target.
        choices[0] = [2, 3]
        self.assertEqual(readout(groups, choices, [0, 2]), (2, 3))

    def test_all_small_boards_against_arrival_outcomes(self):
        # Site 1 is the complement of site 0, while site 3 equals site 2.
        groups = ((0, 1), (2, 3), (4,))
        rows = [(3, 1), (12, 0)]
        rng = np.random.default_rng(117)
        for _ in range(12):
            options = rng.integers(5, size=(5, 2))
            for board in product((0, 1), repeat=5):
                x = np.array(board)
                origins = np.flatnonzero(x)
                gain, guaranteed = readout(groups, options, origins)
                extra = parity.equations(options, x)
                rank, fixed = parity.eliminate([(m, 0) for m, _ in rows]+extra)
                self.assertEqual((gain, guaranteed), (rank-len(rows), len(fixed)))

                # Compare with actual arrival patterns on readable cells.
                targets = [d for i in origins for d in set(options[i])]
                watch = (x == 0) & (np.bincount(targets, minlength=5) <= 2)
                outcomes = defaultdict(list)
                for a, b, c in product((0, 1), repeat=3):
                    labels = np.array([a, 1-a, b, b, c])
                    land = options[origins, labels[origins]]
                    arrivals = np.bincount(land, minlength=5) == 1
                    outcomes[tuple(arrivals[watch])].append(labels)
                self.assertEqual(1 << gain, len(outcomes))
                for survivors in outcomes.values():
                    self.assertEqual(guaranteed, int((np.ptp(survivors, axis=0) == 0).sum()))

    def test_observed_groups_reproduce_116_pilot(self):
        seed = 15400117
        truth, target = prior._setting(seed, 'coupled')
        graph = prior.design.frozen()
        v, k, pins, _, baseline = prior._calibrate(seed, 'coupled', graph, truth, target)
        model, _ = prior.measure.deduce(v, k, pins, baseline)
        _, uncertain, weight, _ = model.update()
        p = prior.measure.plan(model, uncertain, weight,
                               np.random.default_rng([seed, 116003]))['planned']
        y = prior.world.step(p.x, target, truth[p.bit])
        rows = model.rows + prior.measure._rows(model.targets[p.bit], p.x, y)
        sites = np.flatnonzero(model.labels[:, 0] != model.labels[:, 1])
        groups = partition(rows, sites)
        self.assertEqual((len(groups), sum(map(len, groups)), max(map(len, groups))),
                         (327, 371, 3))
        homogeneous = [(m, 0) for m, _ in rows]
        rank, known = parity.eliminate(homogeneous)
        origins = [g[0] for g in groups]
        x = np.zeros(48*48, 'u1')
        x[origins] = 1
        for options in model.targets:
            extra = parity.equations(options, x)
            new_rank, fixed = parity.eliminate(homogeneous+extra)
            self.assertEqual(readout(groups, options, origins),
                             (new_rank-rank, len(fixed)-len(known)))
