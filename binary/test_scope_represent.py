"""117. Compare representative selection with all boards and all labelings."""
from collections import Counter
from itertools import product
from unittest import TestCase

import numpy as np

import scope_represent as select


def _arrivals(groups, options, origins):
    """Count observable outcomes directly, including simultaneous collisions.

    Give alternating sites opposite orientations within each component.
    Compare all assignments sharing an outcome to see which bits can vary.
    """
    owner = {i: g for g, group in enumerate(groups) for i in group}
    witnesses = {}
    varying = 0
    for bits in range(1 << len(groups)):
        counts = Counter(options[i][((bits >> owner[i]) ^ i) & 1] for i in origins)
        outcome = frozenset(j for j, n in counts.items() if n == 1 and j not in origins)
        varying |= bits ^ witnesses.setdefault(outcome, bits)
    rank = len(witnesses).bit_length()-1
    assert 1 << rank == len(witnesses)
    fixed = sum(len(group) for g, group in enumerate(groups) if not varying >> g & 1)
    return rank, fixed


class Representatives(TestCase):
    def test_all_subsets_including_multiple_sites_per_group(self):
        rng = np.random.default_rng(11723)
        n = 6
        patterns = [((0, 2, 3), (1, 4), (5,)),
                    ((0, 5), (1, 3), (2,), (4,)),
                    tuple((i,) for i in range(n))]
        for trial in range(30):
            groups = patterns[trial % 3]
            # Two injective translations into a permuted set of targets.
            # Vary the number of possible blockers by adding extra cells.
            size = n+trial % 4
            order = rng.permutation(size)
            shifts = rng.choice(size, 2, replace=False)
            options = np.stack([np.roll(order, int(k)) for k in shifts], axis=1)
            priorities = rng.integers(100, size=len(groups)).tolist()
            values = {i: p for c, p in zip(groups, priorities) for i in c}
            bad = select.conflicts(groups, options)
            best, independent = (0, 0), (0, 0, 0)
            for flags in product((0, 1), repeat=n):
                chosen = frozenset(i for i, flag in enumerate(flags) if flag)
                result = _arrivals(groups, options, chosen)
                best = max(best, result)
                full = result[0] == len(chosen)
                self.assertEqual(full, not any(c <= chosen for c in bad))
                if full:
                    independent = max(independent, (*result, sum(values[i] for i in chosen)))
            board, _, stats = select._design(groups, [options], 0, priorities)
            score = _arrivals(groups, options, board.origins)
            self.assertTrue(stats['exact'])
            self.assertEqual(score, (board.gain, board.guarantee))
            self.assertEqual(score, best)
            self.assertEqual((*score, sum(values[i] for i in board.origins)), independent)

    def test_cycle_parallel_edges_and_blocked_path(self):
        groups = ((0,), (1,), (2,))
        triangle = np.array([[3, 4], [4, 5], [5, 3]])
        self.assertEqual(select.conflicts(groups, triangle), (frozenset(range(3)),))
        parallel = np.array([[3, 4], [4, 3], [5, 6]])
        self.assertEqual(select.conflicts(groups, parallel), (frozenset((0, 1)),))
        # The landing path 2--4--3 loses rank only if grains at 2 and 3
        # block both endpoints while grains at 0 and 1 supply both edges.
        path = np.array([[2, 4], [4, 3], [5, 6], [7, 8]])
        self.assertEqual(select.conflicts(groups+((3,),), path), (frozenset(range(4)),))
        self.assertEqual(select.conflicts(groups, path), ())
        with self.assertRaises(ValueError):
            select.conflicts(groups, np.array([[3, 4], [3, 5], [3, 6]]))

    def test_ties_prefer_more_sites_then_larger_priority(self):
        # Rank two is optimal. Taking both singletons would lose the
        # doubleton, even if both singletons had higher priority.
        groups = ((0, 1), (2,), (3,))
        options = np.array([[2, 3], [2, 3], [4, 5], [6, 7],
                            [0, 1], [0, 1], [0, 1], [0, 1]])
        targets = np.stack([options, options])
        weight = np.array([1., 1., .2, .1, 0., 0., 0., 0.])
        answers = []
        for seed in (1, 2):
            plans, meta = select.plan(groups, targets, weight, 1, np.random.default_rng(seed))
            winner = plans['planned']
            self.assertTrue(all(c['exact'] for c in meta['commands']))
            self.assertEqual((winner.gain, winner.guarantee), (2, 3))
            self.assertIn(3, winner.origins)
            self.assertEqual(plans['repeat'].origins, winner.origins)
            answers.append(winner)
        self.assertEqual(*answers)

    def test_capped_cover_is_feasible_and_deterministic(self):
        conflicts = tuple(frozenset(c) for c in ((0, 1), (1, 2), (3, 4), (5,)))
        costs = dict(enumerate([2, 7, 2, 5, 4, 3]))
        optimal, _, exact = select.cover(conflicts, costs)
        self.assertTrue(exact)
        self.assertEqual(optimal, {0, 2, 4, 5})
        capped, _, exact = select.cover(conflicts, costs, limit=0)
        self.assertFalse(exact)
        self.assertTrue(all(c & capped for c in conflicts))
        self.assertEqual(capped, select.cover(conflicts, costs, limit=0)[0])
