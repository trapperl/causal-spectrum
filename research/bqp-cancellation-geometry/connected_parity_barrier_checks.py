"""Verify the joint independence/translation obstruction on shared-vertex graphs."""
from fractions import Fraction
from itertools import combinations
from random import Random
from unittest.mock import patch

from bqp_experiment_v5 import binary_kernel, reference
from cancellation_geometry_v9 import value
from conditional_parity_certificate import analyze
import joint_pattern
from joint_pattern import Compiled, compile_joint, factor_moments, reduce_pattern
from shared_guard_forms import polar


def edge_sets(k):
    if k < 3:
        raise ValueError('a clique needs at least three vertices')
    return [list(combinations(range(k), 2)),
            list(combinations((0, *range(k, 2*k-1)), 2))]


def circuit(k, complement=True):
    groups = edge_sets(k)
    vertices = 2*k - 1
    edges = sum(map(len, groups))
    gates = [('H', i) for i in range(vertices + edges)]
    acc = vertices + edges
    j = 0
    for group, pairs in enumerate(groups):
        for a, b in pairs:
            c = vertices + j
            helper = acc + 2 + j
            gates.extend([('CCX', a, b, helper), ('CCX', helper, c, acc + group)])
            j += 1
    out = acc + 2 + edges
    gates.append(('CCX', acc, acc + 1, out))
    if complement:
        gates.append(('X', out))
    return gates, out


def nand_mass(k):
    single = Fraction(k+1, 1 << k)
    both = Fraction(k*k + 1, 1 << (2*k-1))
    return Fraction(3, 4) + (2*single-both)/4


def selected_core(compiled, mask):
    # Grant exact removal of names outside this one parity's causal support.
    phase = set()
    for i in (0, 1):
        if mask & (1 << i):
            phase.symmetric_difference_update(compiled.polynomials[i])
    used = 0
    for term in phase:
        used |= term
    original_seeds = compiled.variables - compiled.named_controls
    eqs = [eq for j, eq in enumerate(compiled.polynomials[2:], original_seeds)
           if used >> j & 1]
    for eq in eqs:
        for term in eq:
            used |= term
    rows = (row for poly in [phase, *eqs] for row in polar(poly, used))
    assert list(binary_kernel(rows, used)) == []
    selected = Compiled(compiled.variables, len(eqs), (phase, *eqs), 0, False)
    parts = factor_moments(selected).parts
    assert len(parts) == 1 and len(parts[0].equations) == len(eqs)
    return len(eqs)


def planner_checks():
    for k in (3, 4, 5, 8, 16, 32):
        gates, out = circuit(k)
        compiled = compile_joint(gates, out)
        h = k*(k-1)
        for complement in (False, True):
            check_gates, check_out = circuit(k, complement)
            report = analyze(check_gates, check_out)
            assert len(report.payloads) == 2
            assert report.certificate.label == ('YES' if complement else 'NO')
            assert report.certificate.upper - report.certificate.lower == Fraction(1, 4)
        assert len(gates) == 2*k + 1 + 3*h
        assert compiled.named_controls == h
        assert [selected_core(compiled, s) for s in (1, 2, 3)] == [h//2, h//2, h]
        reduced = reduce_pattern(compiled.polynomials, compiled.target, compiled.variables)
        assert not reduced.layers and not reduced.impossible
        assert len(reduced.polynomials) == h+2
        assert len(factor_moments(compiled).parts) == 1
        if k <= 4:
            for complement in (False, True):
                circuit_gates, circuit_out = circuit(k, complement)
                expected = nand_mass(k) if complement else 1 - nand_mass(k)
                # Count exact Gauss queries without retaining all call arguments.
                count = 0
                gauss = joint_pattern.quadratic_gap

                def counted(*args):
                    nonlocal count
                    count += 1
                    return gauss(*args)

                with patch.object(joint_pattern, 'quadratic_gap', counted):
                    result = joint_pattern.solve(circuit_gates, circuit_out, inverse_error=4)
                assert result.lower == result.upper == expected
                assert count == (1 << (h+2))-1
                assert result.label == ('YES' if complement else 'NO')
                if k == 3:
                    assert reference(circuit_gates, circuit_out)[0] == expected
            print(f'k={k}: exact NAND probability {nand_mass(k)}, {count} Gauss queries per label')
        else:
            print(f'k={k}: {len(gates)} gates; {h} connected names; predicted 2^{h+2}-1 queries')


def conditional_checks():
    for k in range(3, 9):
        groups = edge_sets(k)
        total_quarters = 0
        for x in range(1 << (2*k-1)):
            active = [any(x >> a & 1 and x >> b & 1 for a, b in pairs)
                      for pairs in groups]
            total_quarters += 4 - int(all(active))
        assert Fraction(total_quarters, 4 << (2*k-1)) == nand_mass(k)


def physical_derivative_checks():
    # On one triangle, exhaust every nonzero direction and every input label.
    # A nonconstant first derivative rules out a physical constant shift.
    terms = {(1 << a) | (1 << b) | (1 << (3+i))
             for i, (a, b) in enumerate(combinations(range(3), 2))}
    truth = [value(terms, x) for x in range(64)]
    for d in range(1, 64):
        assert {truth[x] ^ truth[x ^ d] for x in range(64)} == {0, 1}


def certificate_controls():
    # A triangle cannot have exactly one selected endpoint on all three edges.
    gates = [('H', i) for i in range(3)]
    gates += [('CCX', a, b, 3) for a, b in combinations(range(3), 2)]
    report = analyze(gates, 3)
    assert not report.payloads and report.certificate.label == 'UNRESOLVED'
    # A constant offset can make a conditionally constant guard equal one.
    offset = [('H', 0), ('H', 1), ('CCX', 0, 1, 2), ('X', 2), ('CX', 2, 3)]
    report = analyze(offset, 3)
    assert not report.payloads and reference(offset, 3)[0] == Fraction(3, 4)
    # Two identical outputs share their fair seed and cannot count as two private parities.
    shared = [('H', 0), ('CX', 0, 1), ('CCX', 0, 1, 2)]
    report = analyze(shared, 2)
    assert not report.payloads and reference(shared, 2)[0] == Fraction(1, 2)

    rng = Random(752)
    for _ in range(100):
        gates = [('H', i) for i in range(5)]
        for _ in range(12):
            arity = rng.randrange(1, 4)
            gates.append((('X', 'CX', 'CCX')[arity-1], *rng.sample(range(7), arity)))
        gates.append(('CCX', 5, 6, 7))
        if rng.randrange(2):
            gates.append(('X', 7))
        cert = analyze(gates, 7).certificate
        assert cert.lower <= reference(gates, 7)[0] <= cert.upper


if __name__ == '__main__':
    physical_derivative_checks()
    conditional_checks()
    certificate_controls()
    planner_checks()
