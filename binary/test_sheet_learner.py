"""Independent probes, matching, demand and demo replay for experiment 005."""
from itertools import combinations
import unittest

import numpy as np

from sheet_learner import demand, empty, match, solve
from sheet_search import search, UNKNOWN
from sheet_world import ROWS, execute, make, read


def truth(wiring):
    b, x, y = np.indices((6, 4, 4))
    return read(wiring, *(np.broadcast_to(a, (len(wiring), 6, 4, 4)) for a in (b, x, y)))


class Ledger:
    """Charge every observed cell once. No bulk access to the hidden tables."""

    def __init__(self, answers, initial):
        self._answers = answers
        self.known = initial.copy()
        self.calls = [[] for _ in answers]

    def ask(self, books, buttons, left, right):
        keys = tuple(zip(books, buttons, left, right))
        if len(set(keys)) != len(keys) or any(self.known[k] != UNKNOWN for k in keys):
            raise AssertionError('Probe repeated or already known')
        for i, b, x, y in keys:
            self.calls[i].append(16*b + 4*x + y)
        values = self._answers[books, buttons, left, right]
        self.known[books, buttons, left, right] = values
        return values


def reference_match(old, now, directed):
    """Use literal pairs to count separations and an explicit set for consensus."""
    result = np.full((6, 16), UNKNOWN, dtype=np.uint8)
    probes = set()
    for b in range(6):
        options = list(range(6))
        while True:
            scores = [sum(old[h, x] != old[j, x] and UNKNOWN not in (old[h, x], old[j, x])
                          for h, j in combinations(options, 2)) for x in range(16)]
            if max(scores) == 0:
                break
            x = scores.index(max(scores)) if directed else list(result[b]).index(UNKNOWN)
            result[b, x] = now[b, x]
            probes.add(16*b+x)
            options = [h for h in options if old[h, x] in (UNKNOWN, now[b, x])]
        for x in range(16):
            possible = {old[h, x] for h in options}
            if result[b, x] == UNKNOWN and len(possible) == 1:
                result[b, x] = possible.pop()
    return result, probes


def scalar_demand(memory, rows, program):
    counts = np.zeros(96, dtype=int)
    for row in rows:
        cells = list(row)
        for b, l, r in program:
            x, y = cells[l], cells[r]
            if UNKNOWN in (x, y):
                cells.append(UNKNOWN)
                continue
            v = memory[b, x, y]
            if v == UNKNOWN:
                counts[16*b+4*x+y] += 1
            cells.append(v)
    return counts


class SheetLearnerTests(unittest.TestCase):
    def test_alignment_against_literal_pairs(self):
        world = make(69127, 7)
        rng = np.random.default_rng(69831)
        old = truth(world['wiring'])
        current = truth(rng.permuted(world['wiring'], axis=1))
        for i, n in enumerate([0, 1, 8, 28, 63, 90, 96]):
            old[i].flat[rng.permutation(96)[:n]] = UNKNOWN
        saved = old.copy()
        for directed in (True, False):
            ledger = Ledger(current, empty(len(old)))
            learned, paid = match(old, ledger.ask, directed)
            np.testing.assert_array_equal(old, saved)
            np.testing.assert_array_equal(learned[0], current[0])
            self.assertEqual(paid[-1], 0)
            self.assertTrue((learned[-1] == UNKNOWN).all())
            self.assertTrue(((learned == UNKNOWN) | (learned == current)).all())
            for i in range(len(old)):
                result, probes = reference_match(old[i].reshape(6, 16),
                                                 current[i].reshape(6, 16), directed)
                np.testing.assert_array_equal(learned[i].reshape(6, 16), result)
                self.assertEqual(set(ledger.calls[i]), probes)
                self.assertEqual(paid[i], len(probes))

    def test_no_inference_from_a_single_known_vote(self):
        old = empty(1)
        old[:, :, 0, 0] = 2     # Every candidate supports the same answer.
        old[0, 0, 0, 1] = 3      # Five compatible candidates have no evidence.
        old[0, 1:, 0, 2] = 1     # Even a single missing value prevents a merge.
        for directed in (True, False):
            result, paid = match(old, lambda *_: self.fail('No distinguishing probe'), directed)
            self.assertEqual(paid[0], 0)
            expected = empty(1)
            expected[:, :, 0, 0] = 2
            np.testing.assert_array_equal(result, expected)

    def test_demand_counts_and_blocked_parent(self):
        w = make(69981, 10)
        table = truth(w['wiring'])
        rows = ROWS[w['demos'][:, 0]]
        programs = w['programs'][:, 0].copy()
        rng = np.random.default_rng(19)
        table[rng.random(table.shape) < 0.5] = UNKNOWN
        # Two identical missing children count twice per row. Their parent
        # is unavailable until both arguments have known results.
        rows[:2] = (1, 2, 3)
        programs[:2] = [[1, 0, 1], [1, 0, 1], [3, 3, 4]]
        table[:2] = UNKNOWN
        table[1, 1, 1, 2] = 3
        expected = np.array([scalar_demand(*args) for args in zip(table, rows, programs)])
        self.assertEqual(expected[0].sum(), 32)
        self.assertEqual(expected[0, 16+4+2], 32)
        self.assertEqual(expected[1, 48+15], 16)
        np.testing.assert_array_equal(demand(table, rows, programs), expected)

    def test_partial_batches_and_distinct_finish_times(self):
        w = make(69982, 5)
        table = truth(w['wiring'])
        prior = table.copy()
        missing = [0, 1, 11, 25, 96]
        for i, k in enumerate(missing):
            prior[i].flat[:k] = UNKNOWN
        order = np.random.default_rng(17).permuted(np.tile(np.arange(96), (5, 1)), axis=1)
        ledger = Ledger(table, prior)
        rows = ROWS[w['demos'][:, 0]]

        def until_full(t, x, y):
            status = np.zeros((len(t), 3), int)
            status[:, 1] = (t == UNKNOWN).any((1, 2, 3))
            status[:, 2] = 1
            return np.tile([[0, 0, 0], [0, 0, 0], [0, 3, 4]], (len(t), 1, 1)), status

        result, learned = solve(prior, rows, np.zeros((5, 16)), order,
                                ledger.ask, until_full, False)
        np.testing.assert_array_equal(learned, table)
        np.testing.assert_array_equal(result['paid'], missing)
        np.testing.assert_array_equal(result['searches'], [1, 2, 2, 4, 9])
        for i, k in enumerate(missing):
            np.testing.assert_array_equal(ledger.calls[i], np.argsort(-order[i, :k]))

    def test_paid_only_fit_replay_and_reuse(self):
        w = make(69985, 4)
        actual = truth(w['wiring'])
        rows = ROWS[w['demos'][:, 1]]
        goal = np.take_along_axis(w['targets'][:, 1], w['demos'][:, 1], 1)
        order = np.random.default_rng(14).permuted(np.tile(np.arange(96), (4, 1)), axis=1)
        for directed in (True, False):
            prior = empty(4)
            prior[1] = actual[1]
            ledger = Ledger(actual, prior)
            result, learned = solve(prior, rows, goal, order, ledger.ask, search, directed)
            self.assertEqual(result['paid'][1], 0)
            np.testing.assert_array_equal(learned, ledger.known)
            np.testing.assert_array_equal(result['paid'], list(map(len, ledger.calls)))
            self.assertTrue((prior[0] == UNKNOWN).all())
            for args in zip(learned, rows, result['program']):
                self.assertFalse(scalar_demand(*args).any())
            answer = execute(w['wiring'], result['program'])
            np.testing.assert_array_equal(np.take_along_axis(answer, w['demos'][:, 1], 1), goal)
            def forbidden(*_):
                self.fail('Already solved examples charged extra probes')
            replay, _ = solve(learned, rows, goal, order, forbidden, search, directed)
            np.testing.assert_array_equal(replay['program'], result['program'])
            self.assertFalse(replay['paid'].any())


if __name__ == '__main__':
    unittest.main()
