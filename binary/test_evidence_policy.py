"""Exhaustive panel checks and an independent posterior decision tree."""
from fractions import Fraction
import unittest

from evidence_policy import decide, partitions, schedule, separating
from evidence_world import table


def decision(left, right, remaining, reliability, loss):
    """Use exact probabilities to compare both actions at every history."""
    p = reliability
    a = p**left * (1-p)**right
    b = p**right * (1-p)**left
    belief = a/(a+b)
    stop = loss * min(belief, 1-belief)
    if remaining == 0:
        return stop, 0
    q = belief*p + (1-belief)*(1-p)
    cost = 1 + q*decision(left+1, right, remaining-1, p, loss)[0]
    cost += (1-q)*decision(left, right+1, remaining-1, p, loss)[0]
    return min(stop, cost), int(cost < stop)


class EvidencePolicyTests(unittest.TestCase):
    def test_every_one_gate_panel(self):
        for seed in (11, 22, 33, 44, 55):
            readings = table(seed).tolist()
            for truth, row in enumerate(readings):
                mirror = truth ^ 7
                witnesses = tuple(j for j in range(9) if row[j] != readings[mirror][j])
                self.assertEqual(len(witnesses), 3)
                for gate in range(3, 9):
                    seen = [v if i < 3 or i == gate else -1 for i, v in enumerate(row)]
                    candidates = partitions(readings, seen)
                    if gate in witnesses:
                        self.assertEqual(candidates, (truth,))
                        self.assertEqual(separating(readings, candidates), ())
                    else:
                        self.assertEqual(candidates, tuple(sorted((truth, mirror))))
                        self.assertEqual(separating(readings, candidates), witnesses)
                        for j in witnesses:
                            self.assertEqual(seen[j], -1)
                            for state in candidates:
                                extra = seen.copy()
                                extra[j] = readings[state][j]
                                self.assertEqual(partitions(readings, extra), (state,))

    def test_empty_and_identical_signatures(self):
        readings = table(11).tolist()
        self.assertEqual(partitions(readings, [-1]*9), tuple(range(8)))
        self.assertEqual(separating(readings, ()), ())
        self.assertEqual(separating(readings, tuple(range(8))), tuple(range(9)))
        # The three pair readings have fixed parity, regardless of input state.
        impossible = readings[0].copy()
        impossible[0] ^= 1
        self.assertEqual(partitions(readings, impossible), ())
        readings[1] = readings[0].copy()
        self.assertEqual(partitions(readings, readings[0]), (0, 1))
        self.assertEqual(separating(readings, (0, 1)), ())
        diff = tuple(j for j in range(9) if readings[0][j] != readings[2][j])
        self.assertEqual(separating(readings, (0, 1, 2)), diff)

    def test_active_query_only_when_needed(self):
        readings = table(33).tolist()
        policy = dict(table=readings, actions=schedule(9, 1))
        for truth, row in enumerate(readings):
            for gate in range(3, 9):
                visible = [v if i < 3 or i == gate else -1 for i, v in enumerate(row)]
                calls = []
                def observe(j):
                    self.assertEqual(visible[j], -1)
                    self.assertNotEqual(readings[truth ^ 7][j], row[j])
                    calls.append((j, row[j]))
                    return row[j]
                # Start from a false memory and reveal only requested bits.
                chosen, verified, log = decide(policy, truth ^ 7, visible, observe)
                self.assertEqual((chosen, verified), (truth, True))
                self.assertEqual(log, calls)
                ambiguous = readings[truth ^ 7][gate] == row[gate]
                self.assertEqual(bool(calls), ambiguous)

    def test_no_witness_leaves_memory_unverified(self):
        paired = table(33)[:, :3].tolist()
        policy = dict(table=paired, actions=schedule(9, 1))
        for visible in (paired[0], [-1, -1, -1], [1-x for x in paired[0]]):
            self.assertEqual(decide(policy, 7, visible, self.fail), (7, False, []))

    def test_schedule_against_exact_decision_tree(self):
        for limit in (1, 2, 5):
            for hits, misses in ((1, 1), (3, 1), (9, 1), (7, 3)):
                p = Fraction(hits, hits+misses)
                for loss in (1, 4, 20, 100):
                    grid = schedule(hits, misses, limit=limit, loss=loss)
                    self.assertEqual(len(grid), limit+1)
                    for left in range(limit+1):
                        self.assertEqual(len(grid[left]), limit+1)
                        for right in range(limit+1-left):
                            expected = decision(left, right, limit-left-right, p, loss)[1]
                            self.assertEqual(grid[left][right], expected,
                                             (hits, misses, limit, loss, left, right))

    def test_exact_tie_prefers_stopping(self):
        # At 75% reliability, stopping costs 2 and one last reading costs 1 + 1.
        self.assertEqual(schedule(3, 1, limit=1, loss=4)[0][0], 0)
        self.assertEqual(schedule(3, 1, limit=1, loss=5)[0][0], 1)


if __name__ == '__main__':
    unittest.main()
