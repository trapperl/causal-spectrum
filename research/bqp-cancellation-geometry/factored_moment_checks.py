"""Apply the existing gate solvers and verify factored parity means."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import hybrid, pauli, reference
from cancellation_geometry_v9 import value
from cancellation_geometry_v75 import decide as round75
from joint_pattern import compile_joint, factor_moments, reduce_pattern, solve
from suffix_relevance_checks import block_circuit


def independent_family():
    for m in (2, 3, 8, 32, 128, 256):
        gates, out = block_circuit(m, fair=False)
        p = 1 - ((1 - Fraction(3, 4)**m)/2)**2
        compiled = compile_joint(gates, out)
        factors = factor_moments(compiled)
        assert len(factors.parts) == 2*m
        assert all(len(part.equations) == 1 for part in factors.parts)
        result = solve(gates, out)
        assert result.method == 'joint pattern from independent parity contributions'
        assert result.lower == result.upper == p
        if m <= 32:
            historical = round75(gates, out)
            assert historical.lower == historical.upper == p
            assert hybrid(gates, out, max_terms=4)[0] == p
        if m <= 128:
            exact, stats = pauli(gates, out, components=True, max_terms=4)
            assert exact == p and stats.peak <= 4
        print(f'{len(gates)} gates: {len(factors.parts)} independent groups, exact YES.')


def shared_outputs():
    # All four outputs equal 1 + ab + acd over GF(2).
    gates = [('H', i) for i in range(4)] + [('X', 5), ('CCX', 2, 3, 4),
             ('CCX', 0, 1, 5), ('CCX', 0, 4, 5)]
    gates.extend(('CX', 5, q) for q in (6, 7, 8))
    gates.extend([('CCX', 5, 6, 9), ('CCX', 9, 7, 10), ('CCX', 10, 8, 11)])
    compiled = compile_joint(gates, 11)
    plan = factor_moments(compiled)
    assert plan.width == 4
    for s in range(16):
        assert plan.mean(s) == (Fraction(-1, 2) if s.bit_count() % 2 else 1)
    result = solve(gates, 11)
    assert result.lower == result.upper == reference(gates, 11)[0] == Fraction(3, 4)
    assert Fraction(3, 4)**4 < Fraction(1, 3)


def common_control():
    for m in (2, 8, 32):
        seeds = 4*m + 1
        gates = [('H', i) for i in range(seeds)]
        acc = seeds, seeds + 1
        for i in range(2*m):
            helper = seeds + 2 + i
            gates.extend([('CCX', 2*i + 1, 2*i + 2, helper),
                          ('CCX', 0, helper, acc[i//m])])
        out = seeds + 2 + 2*m
        gates.extend([('CCX', *acc, out), ('X', out)])
        compiled = compile_joint(gates, out)
        plan = factor_moments(compiled)
        assert len(plan.parts) == 1 and len(plan.parts[0].equations) == 2*m
        reduced = reduce_pattern(compiled.polynomials, compiled.target, compiled.variables)
        assert compiled.named_controls - sum(reduced.layers) == 2
        p = 1 - Fraction(1, 2)*((1 - Fraction(1, 2)**m)/2)**2
        result = solve(gates, out)
        assert result.method == 'joint pattern after uniform translations'
        assert result.lower == result.upper == p
        if m == 2:
            assert reference(gates, out)[0] == p


def many_outputs():
    width = 16
    seeds = 6*width
    gates = [('H', i) for i in range(seeds)]
    for j in range(width):
        acc = seeds + j
        gates.append(('X', acc))
        for k in (2*j, 2*j + 1):
            helper = seeds + width + k
            gates.extend([('CCX', 3*k, 3*k + 1, helper), ('CCX', helper, 3*k + 2, acc)])
    out = seeds
    for j in range(1, width):
        target = seeds + 3*width + j
        gates.append(('CCX', out, seeds + j, target))
        out = target
    p = Fraction(25, 32)**width
    for circuit, expected, label in ((gates, p, 'NO'), (gates + [('X', out)], 1-p, 'YES')):
        result = solve(circuit, out, inverse_error=4)
        assert result.method == 'joint pattern from independent parity contributions'
        assert result.lower <= expected <= result.upper and result.label == label
        assert 0 < result.upper - result.lower <= Fraction(1, 4)


def all_parities():
    rng = Random(3257)
    checked = 0
    for _ in range(60):
        gates = [('H', i) for i in range(5)]
        for _ in range(18):
            arity = rng.choice((1, 2, 3, 3))
            gates.append((('X', 'CX', 'CCX')[arity-1], *rng.sample(range(8), arity)))
        gates.extend([('CCX', 5, 6, 8), ('CCX', 8, 7, 9)])
        compiled = compile_joint(gates, 9)
        plan = factor_moments(compiled)
        # Solve the triangular name equations on each original seed, independently
        # of the component partition and quadratic sign-sum implementation.
        guard_count = len(compiled.polynomials) - compiled.named_controls
        labels = []
        for seed in range(32):
            x = seed
            for j, eq in enumerate(compiled.polynomials[guard_count:], 5):
                x |= value(eq, x) << j
            labels.append(sum(value(poly, x) << i
                              for i, poly in enumerate(compiled.polynomials[:guard_count])))
        for s in range(1 << plan.width):
            expected = Fraction(sum((-1)**((s & y).bit_count() % 2) for y in labels), 32)
            assert plan.mean(s) == expected
            checked += 1
        interval = solve(gates, 9)
        assert interval.lower <= reference(gates, 9)[0] <= interval.upper
    print(f'{checked} physical parity means checked against direct seed evaluation.')


if __name__ == '__main__':
    independent_family()
    shared_outputs()
    common_control()
    many_outputs()
    all_parities()
