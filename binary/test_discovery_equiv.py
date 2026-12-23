"""Independent finite-word checks for the behavioral scorer."""
from itertools import product
from random import Random
import unittest

from discovery_equiv import combine, difference, size


def words(max_length):
    for length in range(max_length + 1):
        yield from product(range(3), repeat=length)


def end(machine, word, state=0):
    for action in word:
        state = machine['next'][state][action]
    return state


def bit(machine, word, state=0):
    return machine['out'][end(machine, word, state)]


ZERO = {'next': [[0, 0, 0]], 'out': [0]}
ONE = {'next': [[0, 0, 0]], 'out': [1]}


class DiscoveryEquivalenceTests(unittest.TestCase):
    def test_empty_witness_and_identical_behavior(self):
        self.assertEqual(difference(ZERO, ONE), ())
        self.assertIsNone(difference(ONE, ONE))
        self.assertEqual(size(ONE), 1)

    def test_unreachable_and_redundant_states(self):
        # State 3 cannot be reached. States 1 and 2 lead to one another
        # and have identical future outputs under every action.
        machine = {'next': [[1, 0, 2], [2, 0, 1], [1, 0, 2], [3, 3, 3]],
                   'out': [0, 1, 1, 0]}
        small = {'next': [[1, 0, 1], [1, 0, 1]], 'out': [0, 1]}
        self.assertIsNone(difference(machine, small))
        self.assertEqual(size(machine), 2)
        self.assertEqual(size(combine(machine, small)), 1)
        self.assertEqual(len(combine(machine, machine)['out']), 3)

    def test_long_path_with_cycles(self):
        route = (2, 1, 0, 1) * 12
        edges = [[i + 1 if action == target else 0 for action in range(3)]
                 for i, target in enumerate(route)]
        machine = {'next': edges + [[0] * 3], 'out': [0] * len(route) + [1]}
        self.assertEqual(difference(machine, ZERO), route)
        self.assertEqual(size(machine), len(route) + 1)
        self.assertEqual(difference(combine(machine, ONE), ONE), route)

    def test_small_machines_against_direct_enumeration(self):
        rng = Random(88555)
        def make(n):
            return {'next': [[rng.randrange(n) for _ in range(3)] for _ in range(n)],
                    'out': [rng.randrange(2) for _ in range(n)]}
        for _ in range(80):
            a, b = make(3), make(3)
            xor = combine(a, b)
            # Six states in the disjoint union need at most five refinements.
            disagreements = []
            for word in words(5):
                x, y = bit(a, word), bit(b, word)
                if x != y:
                    disagreements.append(word)
                self.assertEqual(bit(xor, word), x ^ y)
            expected = disagreements[0] if disagreements else None
            self.assertEqual(difference(a, b), expected)
            self.assertEqual(difference(xor, ZERO), expected)
            starts = {end(a, w) for w in words(2)}
            signatures = {tuple(bit(a, w, u) for w in words(3)) for u in starts}
            self.assertEqual(size(a), len(signatures))

    def test_malformed_machines(self):
        for bad in ({}, {'next': [], 'out': []}, {'next': [[0, 0]], 'out': [0]},
                    {'next': [[-1, 0, 0]], 'out': [0]},
                    {'next': [[0, 1, 0]], 'out': [0]},
                    {'next': [[0, 0, 0]], 'out': [2]}):
            with self.assertRaises(ValueError):
                size(bad)
            with self.assertRaises(ValueError):
                difference(ONE, bad)
            with self.assertRaises(ValueError):
                combine(bad, ZERO)


if __name__ == '__main__':
    unittest.main()
