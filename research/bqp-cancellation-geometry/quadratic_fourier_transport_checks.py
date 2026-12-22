"""Exact checks for gate-derived quadratic transport across coherent layers."""
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import reference
from coherent_reduction_barrier import lift
from coherent_reduction_barrier_checks import SOURCE, phase_word
from quadratic_fourier_transport import (compile_fresh_banks, factor, products, reduce_banks,
                                         through_bank)
from shared_value_messages import decide


def truth(poly, x):
    return sum(m & x == m for m in poly) % 2


def signed_phase_bank_checks():
    # For each computational input column, enumerate every nonzero Walsh
    # transition. A certified input sign must equal the output sign on each.
    rng = Random(1701)
    tags = 7
    axes = [1 << j for j in range(5)]
    mons = [sum(c) for k in range(4) for c in combinations(axes, k)]
    accepted = declined = 0
    for index in range(180):
        phase = {m for m in mons if rng.randrange(5) == 0}
        if index % 3 == 0:
            phase = {m for m in phase if (m & tags).bit_count() <= 1}
        readout = {m for m in mons if m.bit_count() <= 2 and rng.randrange(4) == 0}
        pieces = set()
        for a, b in factor(readout):
            pieces ^= a if b is None else products(a, b)
        assert pieces == readout
        zero = rng.choice([0, 1, 3, 7, 8])
        transported = through_bank(readout, phase, tags, zero)
        if transported is None:
            declined += 1
            continue
        accepted += 1
        for x in range(32):
            if x & zero:
                continue
            data = x & ~tags
            for y in range(8):
                amp = sum((-1)**(truth(phase, data | t) ^ (((x ^ y) & t).bit_count() % 2))
                          for t in range(8))
                if amp:
                    assert truth(transported, x) == truth(readout, data | y)
    assert accepted > 15 and declined > 15
    print(f'Walsh transition oracle: {accepted} certified, {declined} declined')


def linked(depth, flip=False):
    # Parities of the two fresh triples encode the same bit. Each next bit
    # is their product, sometimes computed via a new reversible helper.
    gates = SOURCE + [('X', 2)]*flip + [('H', 3), ('H', 4)]
    previous = None
    next_wire = 5
    for j in range(depth):
        if previous is None:
            monomials = [(3, 4)]
        else:
            monomials = [(a, b) for a in previous[:3] for b in previous[3:]]
            if j % 2:
                flag = next_wire
                next_wire += 1
                gates.extend(('CCX', a, b, flag) for a, b in monomials)
                monomials = [(flag,)]
        tags = tuple(range(next_wire, next_wire+6))
        next_wire += 6
        layer = [('H', t) for t in tags]
        gates.extend(layer)
        for triple in (tags[:3], tags[3:]):
            for term in monomials:
                gates.extend(phase_word(*term, triple[0]))
            gates.extend(phase_word(triple[0]))
            for a, b in combinations(triple, 2):
                gates.extend(phase_word(a, b))
        gates.extend(layer)
        previous = tags
    gates.extend(('CCX', a, b, 2) for a in previous[:3] for b in previous[3:])
    gates.append(('CCX', 3, 4, 2))
    return gates


def integration_checks():
    for flip, p in [(False, Fraction(1, 4)), (True, Fraction(3, 4))]:
        source = SOURCE + [('X', 2)]*flip
        gates, out = lift(source, 2, 32, quadratic_readout=True)
        assert reduce_banks(gates, out) == source
        result = decide(gates, out)
        assert result.lower == result.upper == p
        for depth in (1, 2, 9, 100):
            gates = linked(depth, flip)
            assert reduce_banks(gates, 2) == source
            result = decide(gates, 2)
            assert result.lower == result.upper == p
            if depth <= 2:
                assert reference(gates, 2)[0] == p
        print(f'32-vertex quadratic wrapper and 100 dependent banks: exact {p}')
    # Input parities of previously written tags must be retained.
    prefix = [('H', 0), ('CX', 0, 1), ('CX', 1, 2), ('H', 3), ('H', 4)]
    layer = [('H', q) for q in (0, 1)]
    gates = prefix + layer + phase_word(3, 0) + phase_word(4, 1) + layer + [('CCX', 0, 1, 2)]
    shorter = reduce_banks(gates, 2)
    assert shorter is not None and reference(gates, 2)[0] == reference(shorter, 2)[0]
    assert through_bank({3}, {1|4|8, 2|16|32}, 3, 3) is None  # true degree four
    assert through_bank({1}, {3}, 3, 3) is None  # tag-dependent phase change


def independent_product(n, flip=False):
    gates = [('H', q) for q in range(2*n)]
    tags = list(range(2*n, 3*n))
    layer = [('H', t) for t in tags]
    gates += layer
    for i, t in enumerate(tags):
        gates += phase_word(t) + phase_word(2*i, 2*i+1, t)
    gates += layer
    accumulator = tags[0]
    for i, t in enumerate(tags[1:]):
        target = 3*n+i
        gates.append(('CCX', accumulator, t, target))
        accumulator = target
    if flip:
        gates.append(('X', accumulator))
    return gates, accumulator


def fresh_compiler_checks():
    rng = Random(131)
    for _ in range(40):
        gates = [('H', 0), ('H', 1)]
        for tags in ((2, 3, 4), (5, 6, 7)):
            layer = [('H', t) for t in tags]
            gates += layer
            for t in tags:
                gates += phase_word(*rng.sample(range(min(tags)), 2), t)
            for a, b in combinations(tags, 2):
                if rng.randrange(2):
                    gates += phase_word(a, b)
            gates += layer
        # Probe several different functions of both the old and new register.
        for _ in range(4):
            gates.append(('CCX', *rng.sample(range(8), 3)))
        out = rng.randrange(8)
        classical, measured = compile_fresh_banks(gates, out)
        assert reference(classical, measured)[0] == reference(gates, out)[0]
    # Check every output cell for a triangle, not only individual marginals.
    triple = (1, 2, 3)
    triangle = [('H', t) for t in triple]
    for a, b in combinations(triple, 2):
        triangle += phase_word(a, b)
    triangle += phase_word(1) + phase_word(0, 1) + [('H', t) for t in triple]
    for x in (0, 1):
        prefix = [('X', 0)]*x + triangle
        for y in range(8):
            query = [('X', t) for j, t in enumerate(triple) if not (y >> j) & 1]
            query += [('CCX', 1, 2, 4), ('CCX', 3, 4, 5)]
            gates = prefix + query
            converted, measured = compile_fresh_banks(gates, 5)
            expected = Fraction(1, 4) if y.bit_count() % 2 == x else 0
            assert reference(gates, 5)[0] == reference(converted, measured)[0] == expected
    # A reused coherent wire and a data-controlled tag pair are outside this route.
    layer = [('H', 0), ('H', 1)]
    assert compile_fresh_banks([('X', 0)] + layer + phase_word(0, 1) + layer, 1) is None
    assert compile_fresh_banks([('H', 2)] + layer + phase_word(2, 0, 1) + layer, 0) is None
    for n in (2, 4, 16, 64):
        for flip in (False, True):
            gates, out = independent_product(n, flip)
            converted, measured = compile_fresh_banks(gates, out)
            expected = Fraction(3, 4)**n
            if flip:
                expected = 1-expected
            if n <= 4:
                assert reference(gates, out)[0] == reference(converted, measured)[0] == expected
            result = decide(gates, out)
            assert result.lower <= expected <= result.upper
            if n >= 4:
                assert result.label == ('YES' if flip else 'NO')
    print('40 two-bank fair-seed conversions matched exact simulation; product family decided through 64 pairs.')


if __name__ == '__main__':
    signed_phase_bank_checks()
    integration_checks()
    fresh_compiler_checks()
