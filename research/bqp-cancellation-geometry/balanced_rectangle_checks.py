"""Exact checks for balanced_rectangle_proof.md. Run this file with Python 3."""
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v16 import quadratic_gap


def torus_edges(side, step):
    edges = []
    for row in range(side):
        for col in range(side):
            source = side * row + col
            right = side * row + (col + step) % side
            down = side * ((row + step) % side) + col
            edges.extend([(source, right), (source, down)])
    return edges


def gate_list(n, first, second):
    gates = [('H', i) for i in range(n)]
    for target, edges in ((n, first), (n + 1, second)):
        gates.extend(('CCX', a, b, target) for a, b in edges)
    return gates + [('CCX', n, n + 1, n + 2), ('X', n + 2)]


def read_probability(gates):
    """Read the two quadratic accumulators in this gate layout and compute their NAND probability."""
    n = next((i for i, gate in enumerate(gates) if gate[0] != 'H'), len(gates))
    if (gates[:n] != [('H', i) for i in range(n)] or
            gates[-2:] != [('CCX', n, n + 1, n + 2), ('X', n + 2)]):
        raise ValueError('expected fair seeds and a final NAND on fresh wires')
    first, second = set(), set()
    for gate in gates[n:-2]:
        if len(gate) != 4 or gate[0] != 'CCX':
            raise ValueError('expected a quadratic update')
        _, a, b, target = gate
        if not (0 <= a < n and 0 <= b < n and a != b and target in (n, n + 1)):
            raise ValueError('unexpected control or target')
        terms = first if target == n else second
        terms.symmetric_difference_update({(1 << a) | (1 << b)})
    biases = [Fraction(quadratic_gap(frozenset(terms), (1 << n) - 1), 1 << n)
              for terms in (first, second, first ^ second)]
    a, b, both = biases
    return 1 - (1 - a - b + both) / 4


def cross_rank(edges, left):
    rows = {}
    for a, b in edges:
        if (a in left) == (b in left):
            continue
        if b in left:
            a, b = b, a
        rows[a] = rows.get(a, 0) ^ (1 << b)
    basis = {}
    for row in rows.values():
        while row:
            pivot = row.bit_length()
            if pivot not in basis:
                basis[pivot] = row
                break
            row ^= basis[pivot]
    return len(basis)


def small_checks():
    rng = Random(7255)
    count = 0
    for n in (4, 5, 6):
        pairs = list(combinations(range(n), 2))
        for _ in range(4):
            first, second = ([edge for edge in pairs if rng.getrandbits(1)]
                             for _ in range(2))
            gates = gate_list(n, first, second)
            assert read_probability(gates) == reference(gates, n + 2)[0]
            left = set(range(n // 2))
            right_size = n - len(left)
            for edges in (first, second, first + second):
                rank = cross_rank(edges, left)
                signs = [(-1) ** (sum((x >> a & 1) * (x >> b & 1)
                                     for a, b in edges) % 2) for x in range(1 << n)]
                # Enumerate every product set on this split, including empty factors.
                for aa in range(1 << (1 << len(left))):
                    av = [i for i in range(1 << len(left)) if aa >> i & 1]
                    sums = [sum(signs[i | (j << len(left))] for i in av)
                            for j in range(1 << right_size)]
                    for bb in range(1 << (1 << right_size)):
                        total = sum(s for j, s in enumerate(sums) if bb >> j & 1)
                        assert total * total * (1 << rank) <= (1 << n) * len(av) * bb.bit_count()
                        count += 1
    print('12 full gate lists matched statevector simulation;', count, 'rectangle bounds checked.')


def torus_checks():
    rng = Random(359)
    for side in (5, 7, 9, 11):
        n = side * side
        first, second = (torus_edges(side, step) for step in (1, 2))
        unique = {tuple(sorted(edge)) for edge in first + second}
        assert len(unique) == 4 * n
        p = read_probability(gate_list(n, first, second))
        assert (4 * p - 3) ** 2 * (1 << side) <= 9
        if side >= 7:
            assert p >= Fraction(2, 3)
        for edges in (first, second, first + second):
            assert cross_rank(edges, set(range(side))) >= side
            for _ in range(32):
                left = set(rng.sample(range(n), rng.randint((n+2)//3, 2*n//3)))
                assert cross_rank(edges, left) * 96 >= side
        print(f'{side} by {side}: {5*n+2} gates, exact YES probability {p}')


if __name__ == '__main__':
    small_checks()
    torus_checks()
