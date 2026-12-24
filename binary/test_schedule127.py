"""127. Test pruning independently, including false certificates and timeouts."""
from itertools import combinations
from unittest import TestCase

import numpy as np

import scope_anchor as study
import schedule127 as solver
from theorem127 import criterion, subsets


def members(mask):
    return [i for i in range(48) if mask >> i & 1]


class Partition(TestCase):
    def test_forced_additions_against_full_graph(self):
        rng = np.random.default_rng(127)
        for pair in combinations([i for i in range(-6, 7) if i], 2):
            options, = solver._options([pair])
            for size in (0, 8, 16, 24, 36):
                row = sum(1 << i for i in rng.choice(48, size, replace=False).tolist())
                blocked = solver._blocked(row, options, solver.ALL ^ row)
                if not criterion(48, pair, members(row)):
                    self.assertIsNone(blocked)
                    continue
                expected = sum(1 << i for i in members(solver.ALL ^ row)
                               if not criterion(48, pair, members(row)+[i]))
                self.assertEqual(blocked, expected)

    def test_all_subsets_of_an_eight_cell_orbit(self):
        shifts = ((-6, 6), (6, 12))
        # 12 is outside the experiment window. Exercise a distinct second
        # geometry here to stress the partition algorithm in isolation.
        options = solver._options(shifts)
        mask = sum(1 << i for i in range(0, 48, 6))
        valid = [{s for s in subsets(mask) if criterion(48, p, members(s))} for p in shifts]
        for row in subsets(mask):
            for mark in [0]+[1 << i for i in members(row)]:
                found = solver._search(row, options, mark, [10000])
                possible = any((s | mark) in valid[0] and ((row ^ s) | mark) in valid[1]
                               for s in subsets(row))
                self.assertEqual(found is not None, possible)
                if found:
                    a, b = found
                    self.assertEqual((a | b, a & b), (row, mark))
                    self.assertIn(a, valid[0])
                    self.assertIn(b, valid[1])

    def test_budget_hit_does_not_claim_two_impossible(self):
        graph = study.old.design.frozen()
        c, _, _, q, _, _ = study._prepare(15400128, 'blind', graph)
        panels, proof = solver.design(q, limit=0)
        self.assertEqual(proof['reason'], 'node cap')
        self.assertIsNone(proof['min_boards'])
        self.assertEqual(len(panels), 3)
        self.assertEqual(sum(proof['ranks']), len(q.sites)+1)
        self.assertIsNone(study.bridge.inspect(graph, c[0], (c[1][0][:2], c[1][1]), c[2]))

    def test_opposite_twins_and_cost_matching(self):
        graph = study.old.design.frozen()
        for seed, group, reason, count in [(15400128, 'blind', 'shared site', 2),
                                            (15400131, 'saturated', 'no room for anchor', 3),
                                            (15400132, 'obstructed', 'no partition', 3)]:
            c, laws, field, q, proof, schedules = study._prepare(seed, group, graph)
            self.assertEqual((proof['reason'], proof['min_boards']), (reason, count))
            designed = schedules['designed']
            self.assertEqual([int(x.sum()) for b, x in designed], proof['ranks'])
            self.assertTrue(all(not x.flags.writeable for p in schedules.values() for b, x in p))
            self.assertEqual([(b, x.sum()) for b, x in designed],
                             [(b, x.sum()) for b, x in schedules['shuffle']])
            np.testing.assert_array_equal(sum(x for b, x in designed),
                                          sum(x for b, x in schedules['shuffle']))
            choices = []
            for law in laws:
                results = study._observe(graph, c, q, schedules, law, field)
                truth = np.stack([study.old.design.indices(t, field) for t in law])
                for k in ('designed', 'three', 'shuffle'):
                    routes, unknown, information = results[k]
                    self.assertFalse(((routes != truth) & ~unknown).any())
                    if k != 'shuffle':
                        self.assertFalse(unknown.any())
                        self.assertEqual(information['remaining'], 0)
                choices.append(results['designed'][2]['orders'])
            self.assertNotEqual(*choices)
