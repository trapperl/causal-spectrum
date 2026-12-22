"""Exact checks for eliminating unnamed information from requested joint patterns."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import value
from joint_pattern import compile_joint, reduce_pattern, solve


def mismatch(polys, target, x):
    return sum(value(poly, x) << i for i, poly in enumerate(polys)) ^ target


def check_system(polys, target, n):
    reduced = reduce_pattern(polys, target, n)
    original_count = remaining_count = 0
    for x in range(1 << n):
        original = mismatch(polys, target, x)
        original_count += original == 0
        if not reduced.impossible:
            residual = mismatch(reduced.polynomials, reduced.target, x)
            from_sources = sum(((original & mask).bit_count() % 2) << i
                               for i, mask in enumerate(reduced.sources))
            assert from_sources == residual
            remaining_count += residual == 0
    assert original_count * (1 << sum(reduced.layers)) == remaining_count
    return reduced


def algebra_checks():
    # Only the combination of these two conditions survives the common fair bit.
    reduced = check_system(({1, 6}, {1, 24}), 1, 5)
    assert reduced.layers == (1,) and reduced.sources == (3,)
    assert check_system(({0, 3}, {3}), 0, 2).impossible
    rng = Random(4263)
    for n in range(1, 8):
        terms = [i for i in range(1 << n) if i.bit_count() <= 2]
        for _ in range(80):
            width = rng.randrange(8)
            polys = [set(rng.sample(terms, rng.randrange(min(7, len(terms)) + 1)))
                     for _ in range(width)]
            check_system(polys, rng.randrange(1 << width), n)


def block_circuit(m, fair):
    groups = 1 if fair else 2
    seed_count = 3 * groups * m + (2 if fair else 0)
    gates = [('H', i) for i in range(seed_count)]
    acc = (seed_count - 2, seed_count - 1) if fair else (seed_count, seed_count + 1)
    helper_base = max(acc) + 1
    for j in range(groups):
        for i in range(m):
            k = m*j + i
            helper = helper_base + k
            gates.extend([('CCX', 3*k, 3*k + 1, helper),
                          ('CCX', helper, 3*k + 2, acc[j])])
    out = helper_base + groups*m
    gates.extend([('CCX', *acc, out), ('X', out)])
    return gates, out


def circuit_checks():
    for m in (2, 3, 8, 64, 256):
        gates, out = block_circuit(m, fair=True)
        original = compile_joint(gates, out)
        reduced = reduce_pattern(original.polynomials, original.target, original.variables)
        assert original.named_controls == m and reduced.layers == (2, m)
        assert not reduced.polynomials and not reduced.impossible
        result = solve(gates, out)
        assert result.lower == result.upper == Fraction(3, 4)
        if m <= 3:
            assert reference(gates, out)[0] == result.lower
    print(f'{len(gates)} gates, {m} names, layers {reduced.layers}, exact answer {result.lower}')
    for m in (2, 3, 8, 32):
        gates, out = block_circuit(m, fair=False)
        original = compile_joint(gates, out)
        reduced = reduce_pattern(original.polynomials, original.target, original.variables)
        assert original.named_controls == 2*m and not reduced.layers
        assert len(reduced.polynomials) == 2*m + 2
        if m <= 3:
            p = 1 - ((1 - Fraction(3, 4)**m)/2)**2
            result = solve(gates, out)
            assert result.lower == result.upper == p == reference(gates, out)[0]
    print(f'{m} blocks per accumulator, {original.named_controls} names, no constant shifts')
    # Check the full gate entry point with sparse wire labels and mixed updates.
    rng = Random(61211)
    for _ in range(35):
        gates = [('H', w) for w in (4, 1, 6, 3)]
        for _ in range(15):
            arity = rng.randrange(1, 4)
            gates.append((('X', 'CX', 'CCX')[arity-1], *rng.sample(range(8), arity)))
        out = rng.randrange(8)
        p = reference(gates, out)[0]
        result = solve(gates, out)
        assert result.lower <= p <= result.upper and result.upper-result.lower <= Fraction(1,8)


if __name__ == '__main__':
    algebra_checks()
    circuit_checks()
    print('All pointwise source, mass identity and gate checks passed.')
