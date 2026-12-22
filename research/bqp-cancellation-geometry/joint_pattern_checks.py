"""Reproduce the exact controls and the many-guard examples."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import value
from cancellation_geometry_v42 import Unsupported
from joint_pattern import compile_joint, pattern_interval, solve, walsh_pattern


def contains(interval, p, inverse):
    assert 0 <= interval.lower <= p <= interval.upper <= 1
    assert interval.upper - interval.lower <= Fraction(1, inverse)
    if inverse >= 4 and p <= Fraction(1, 3):
        assert interval.label == 'NO'
    if inverse >= 4 and p >= Fraction(2, 3):
        assert interval.label == 'YES'


def circuit(n, guards, flip):
    gates = [('H', i) for i in range(n)]
    for i, terms in enumerate(guards, n):
        gates.append(('X', i))  # This guard passes when the given polynomial is zero.
        for term in terms:
            wires = [j for j in range(n) if term >> j & 1]
            gates.append((('X', 'CX', 'CCX')[len(wires)], *wires, i))
    out = n
    for j in range(1, len(guards)):
        target = n + len(guards) + j - 1
        gates.append(('CCX', out, n + j, target))
        out = target
    if flip:
        gates.append(('X', out))
    return gates, out


def native_checks():
    rng = Random(1805)
    for j in range(24):
        n = rng.randrange(2, 7)
        terms = [s for s in range(1 << n) if s.bit_count() <= 2]
        guards = [rng.sample(terms, rng.randrange(1, len(terms) + 1))
                  for _ in range(rng.randrange(1, 6))]
        gates, out = circuit(n, guards, j % 2)
        p = reference(gates, out)[0]
        interval = solve(gates, out)
        contains(interval, p, 8)
        assert interval.upper == interval.lower
    for gates in ([('H', 0), ('H', 0)], [('X', 0), ('H', 1)]):
        try:
            solve(gates, gates[-1][-1])
        except Unsupported:
            continue
        raise AssertionError('unsupported circuit accepted')


def approximate_controls():
    width = 16
    counts = {0: 8, 3: 1, 7: 1, 65535: 2}
    for target in (0, 3, 8, 65535):
        def moment(s):
            return Fraction(sum(v * (-1)**((s & x).bit_count() % 2)
                                for x, v in counts.items()), sum(counts.values()))
        contains(pattern_interval(width, target, moment, 4),
                 Fraction(counts.get(target, 0), sum(counts.values())), 4)
    assert pattern_interval(0, 0, lambda s: 1).lower == 1


def walsh_checks():
    n = 5
    phase = {7, 26, 9, 4}
    forms = [1, 2, 4, 8, 16, 7, 11, 8, 1, 3, 5, 17, 12, 19, 0, 31]
    masses = {}
    for y in range(1 << n):
        amplitude = sum((-1)**(value(phase, x) ^ ((x & y).bit_count() % 2))
                        for x in range(1 << n))
        label = sum(((s & y).bit_count() % 2) << i for i, s in enumerate(forms))
        masses[label] = Fraction(amplitude ** 2, 1 << (2*n))
    assert sum(masses.values()) == 1
    for target in (max(masses, key=masses.get), 0, 1):
        contains(walsh_pattern(phase, n, forms, target, 4), masses.get(target, 0), 4)



def naming_checks():
    # The fair accumulator stays fair conditional on all the other seed bits.
    for blocks in range(1, 5):
        acc, enable = 3 * blocks, 3 * blocks + 1
        gates = [('H', i) for i in range(enable + 1)]
        for i in range(blocks):
            helper = enable + 1 + i
            gates.extend([('CCX', 3*i, 3*i+1, helper), ('CCX', helper, 3*i+2, acc)])
        out = enable + 1 + blocks
        gates.extend([('CCX', acc, enable, out), ('X', out)])
        result = compile_joint(gates, out)
        assert result.named_controls == blocks
        assert len(result.polynomials) == blocks + 2
        assert reference(gates, out)[0] == Fraction(3, 4)
        contains(solve(gates, out), Fraction(3, 4), 8)

    # Two quadratic controls can both require names at the same gate.
    gates = [('H', i) for i in range(4)] + [
        ('CCX', 0, 1, 4), ('CCX', 2, 3, 5), ('CCX', 4, 5, 6), ('CX', 6, 7)]
    compiled = compile_joint(gates, 7)
    assert compiled.named_controls == 2
    contains(solve(gates, 7), reference(gates, 7)[0], 8)


def scaled_approximation():
    # A computed cubic forces a name before the conjunction, whose other
    # guards make the approximate mask enumeration cheaper than the full one.
    n = 3
    gates = [('H', i) for i in range(n)]
    gates.extend([('CCX', 0, 1, 3), ('CCX', 2, 3, 4), ('X', 4)])
    guards = [4]
    for i in range(13):
        wire = 5 + i
        gates.extend([('X', wire), ('CCX', 0, 1, wire)])
        guards.append(wire)
    out = guards[0]
    for i, other in enumerate(guards[1:]):
        target = 18 + i
        gates.append(('CCX', out, other, target))
        out = target
    compiled = compile_joint(gates, out)
    assert compiled.named_controls == 1 and len(compiled.polynomials) == 15
    contains(solve(gates, out, 4), reference(gates, out)[0], 4)


def many_guards():
    n = 16
    guards = [[(1 << i) | (1 << ((i + 1) % n))] for i in range(n)]
    count = sum(all(not value(g, x) for g in guards) for x in range(1 << n))
    for flip in (False, True):
        gates, out = circuit(n, guards, flip)
        p = Fraction(count, 1 << n)
        if flip:
            p = 1 - p
        interval = solve(gates, out, 4)
        contains(interval, p, 4)
        print(f'{len(gates)} gates: p={p}, interval=[{interval.lower}, {interval.upper}], {interval.label}')


if __name__ == '__main__':
    native_checks()
    approximate_controls()
    walsh_checks()
    many_guards()
    naming_checks()
    scaled_approximation()
    print('Native statevector, exact distribution, direct Walsh and exhaustive cycle controls passed.')
