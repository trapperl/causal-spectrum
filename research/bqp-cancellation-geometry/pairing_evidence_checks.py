"""Independent checks for vector collisions, pairing certificates and the tag expansion."""
from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import value
from pairing_evidence import analyze, collision_bounds, spread_rejections
from weighted_conditioning_checks import make_circuit


def collision_checks():
    rng = Random(2372)
    for n, r, inv in [(3, 4, 4), (7, 3, 4), (13, 2, 2), (3, 13, 2)]:
        terms = [t for t in range(1 << n) if t.bit_count() <= 3]
        guards = [rng.sample(terms, min(len(terms), 5)) for _ in range(r)]
        labels = [sum(value(g, x) << i for i, g in enumerate(guards))
                  for x in range(1 << n)]
        counts = Counter(labels)
        actual = Fraction(sum(v*v for v in counts.values()), 1 << (2*n))
        cert = collision_bounds(guards, n, inv)
        assert 0 <= cert.lower <= actual <= cert.upper <= 1
        true_equal = Fraction(sum(y == labels[x ^ cert.best_shift]
                                  for x, y in enumerate(labels)), len(labels))
        assert true_equal <= cert.equality_upper
        if max(n, r) <= 7:
            assert cert.lower == actual == cert.upper


def gate_checks():
    for r in (2, 4, 16, 64):
        for flip in (False, True):
            gates, out = make_circuit(r, flip, 2, nonlinear=True)
            cert = analyze(gates, out)
            assert (cert.lower, cert.upper) == ((Fraction(3,8), 1) if flip else (0, Fraction(5,8)))
    gates = [('H', i) for i in range(8)]
    for i in range(4):
        gates.extend([('X', 8+i), ('CCX', 2*i, 2*i+1, 8+i)])
    gates.extend([('CCX', 8, 9, 12), ('CCX', 12, 10, 13), ('CCX', 13, 11, 14)])
    p = Fraction(3,4)**4
    cert = analyze(gates, 14)
    assert cert.method.startswith('joint') and p <= cert.upper < Fraction(2,3)
    assert reference(gates, 14)[0] == p
    print('Four overlapping failure events:', p, cert.upper, cert.label)


def label_barrier():
    n = 3
    labels = [[int(x == 7) for x in range(8)], [int(x != 0) for x in range(8)]]
    for d in range(8):
        for e in range(8):
            laws = [Counter((row[x] ^ row[x^d], row[x] ^ row[x^e]) for x in range(8))
                    for row in labels]
            assert laws[0] == laws[1]
    for flip in (False, True):
        gates = [('H', i) for i in range(n)]
        if flip:
            gates.extend(('X', i) for i in range(n))
        gates.extend([('CCX', 0, 1, 3), ('CCX', 3, 2, 4)])
        if flip:
            gates.append(('X', 4))
        gates.append(('CX', 4, 5))
        assert analyze(gates, 5).label == 'UNRESOLVED'
        assert reference(gates, 5)[0] == (Fraction(7,8) if flip else Fraction(1,8))


def expansion_checks():
    quarter = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)]
    copied = quarter + [('CX', 2, 3)]
    assert analyze(copied, 3).label == 'UNRESOLVED'
    for source, out in ((copied, 3), (quarter + [('X', 2)], 2),
                        ([('H', 7), ('H', 7)], 7), ([('X', 2)], 2), ([], 0)):
        p = reference(source, out)[0]
        gates, final, guards = spread_rejections(source, out)
        assert reference(gates, final)[0] == p
        masses = []
        for label in product((0, 1), repeat=3):
            check = list(gates)
            check.extend(('X', w) for w, b in zip(guards, label) if not b)
            check.extend([('CCX', guards[0], guards[1], final+1),
                          ('CCX', final+1, guards[2], final+2)])
            masses.append(reference(check, final+2)[0])
        col = sum(x*x for x in masses)
        assert sum(masses) == 1 and col == p*p+(1-p)**2/4
        if p <= Fraction(1,3):
            assert col <= Fraction(1,4)
        if p >= Fraction(2,3):
            assert col >= Fraction(4,9)
        if source == copied:
            cert = analyze(gates, final)
            assert cert.label == 'NO'
            print('Expanded 1/4 circuit:', col, cert.upper, cert.label)


if __name__ == '__main__':
    collision_checks()
    gate_checks()
    label_barrier()
    expansion_checks()
    print('All exact, finite-field, label, and native expansion controls passed.')
