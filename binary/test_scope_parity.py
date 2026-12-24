from unittest import TestCase

import numpy as np

from scope_parity import complete, eliminate, equations


def accepts(rows, assignment):
    return all((mask & assignment).bit_count() % 2 == rhs for mask, rhs in rows)


def arrivals(options, x, assignment):
    # Direct integer counts for an independent check of the arrival rows.
    targets = [options[i, (assignment >> int(i)) & 1] for i in np.flatnonzero(x == 1)]
    y = x.copy()
    y[(x == 0) & (np.bincount(targets, minlength=len(x)) == 1)] = 1
    return y


class Parity(TestCase):
    def test_weighted_orientation_and_tie(self):
        # Bits 0 and 1 agree and bit 2 is their complement. Bit 3 is
        # forced, bit 4 is free. The first vote is outweighed, then tied.
        rows = [(3, 0), (6, 1), (8, 1)]
        preferred = [1, 0, 1, 0, 1]
        np.testing.assert_array_equal(complete(rows, preferred, [3, 2, 2, 8, 0]),
                                      [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(complete(rows[::-1], preferred, [4, 2, 2, 8, 0]),
                                      [1, 1, 0, 1, 1])
        self.assertEqual(eliminate(rows), (3, {3: 1}))

    def test_maximal_agreement_on_small_pair_systems(self):
        rng = np.random.default_rng(1169)
        for _ in range(80):
            witness = int(rng.integers(64))
            masks = [1 << int(i) | 1 << int(j) for i, j in rng.integers(6, size=(5, 2))]
            rows = [(m, (m & witness).bit_count() % 2) for m in masks]
            preferred, weights = rng.integers(2, size=6), rng.integers(5, size=6)
            answer = complete(rows, preferred, weights)
            bits = 1 << np.arange(6)
            self.assertTrue(accepts(rows, int(answer @ bits)))
            possible = [a for a in range(64) if accepts(rows, a)]
            best = max(weights[((a & bits) != 0) == preferred].sum() for a in possible)
            self.assertEqual(weights[answer == preferred].sum(), best)

    def test_consistent_extension_for_general_rows(self):
        rows = [(7, 1)]
        np.testing.assert_array_equal(complete(rows, [0]*3, [1, 2, 2]), [1, 0, 0])
        np.testing.assert_array_equal(complete(rows, [0]*3, [2]*3), [0, 0, 1])
        with self.assertRaises(ValueError):
            complete(rows + [(7, 0)], [0]*3, [1]*3)
        with self.assertRaises(ValueError):
            complete(rows, [0]*2, [1]*2)

    def test_partial_information_from_two_panels(self):
        # Each panel by itself has several possible senders and no unit
        # row. Observing the same arrival after adding grain 2 fixes its
        # choice, even though the two original senders stay ambiguous.
        options = np.array([[3, 4]]*5)
        x = np.array([1, 1, 0, 0, 2])
        rows = equations(options, x, arrivals(options, x, 6))
        x[2] = 1
        extra = equations(options, x, arrivals(options, x, 6))
        self.assertEqual(eliminate(rows), (1, {}))
        self.assertEqual(eliminate(extra), (1, {}))
        self.assertEqual(eliminate(rows + extra), (2, {2: 1}))

    def test_collision_at_higher_fan_in(self):
        x = np.array([1, 1, 1, 0, 2])
        options = np.array([[3, 4]]*5)
        self.assertEqual(equations(options, x), [])
        self.assertEqual(equations(options, x, x), [])
        options[0] = 3
        y = arrivals(options, x, 6)
        self.assertEqual(eliminate(equations(options, x, y)), (2, {1: 1, 2: 1}))
        options[1] = 3
        with self.assertRaises(ValueError):
            eliminate(equations(options, x, y))

    def test_absent_sender_and_blocked_destination(self):
        options = np.array([[1, 1], [2, 3], [2, 3], [2, 3]])
        x = np.array([1, 1, 2, 0])
        self.assertEqual(eliminate(equations(options, x, x)), (1, {1: 0}))
        x[1] = 0
        with self.assertRaises(ValueError):
            eliminate(equations(options, x, x))
        with self.assertRaises(ValueError):
            eliminate(equations(options, x, [0, 1, 2, 1]))

    def test_high_indices_and_unknown_values_at_planning(self):
        x = np.zeros((48, 48), 'u1')
        x.flat[-1] = 1
        options = np.zeros((x.size, 2), dtype=int)
        options[-1, 1] = 1
        self.assertEqual(eliminate(equations(options, x)), (1, {2303: 0}))
        y = x.copy()
        y.flat[1], y.flat[-1] = 1, 0
        self.assertEqual(eliminate(equations(options, x, y)), (1, {2303: 1}))

    def test_reduction_against_small_exhaustive_systems(self):
        rng = np.random.default_rng(2304)
        for _ in range(120):
            rows = rng.integers([64, 2], size=(8, 2)).tolist()[:rng.integers(9)]
            possible = [a for a in range(64) if accepts(rows, a)]
            if not possible:
                with self.assertRaises(ValueError):
                    eliminate(rows)
                continue
            rank, forced = eliminate(rows)
            self.assertEqual(len(possible), 1 << (6-rank))
            values = [{(a >> i) & 1 for a in possible} for i in range(6)]
            self.assertEqual(forced, {i: min(v) for i, v in enumerate(values) if len(v) == 1})

    def test_binary_predictions_against_all_local_assignments(self):
        rng = np.random.default_rng(116)
        x = np.array([1]*5 + [0]*5 + [2])
        for _ in range(28):
            options = rng.integers(len(x), size=(len(x), 2))
            guaranteed = eliminate(equations(options, x))[1].keys()
            for a in range(32):
                y = arrivals(options, x, a)
                rows = equations(options, x, y)
                self.assertTrue(accepts(rows, a))
                self.assertTrue(guaranteed <= eliminate(rows)[1].keys())
