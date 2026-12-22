"""Run from this directory with python coherent_reduction_barrier_checks.py."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from random import Random

from affine_branch_expansion import checked_budget
from bqp_experiment_v5 import (bitlist, cancel_involutions, cone, decision_polynomial,
                               phase_gates, reference)
from cancellation_geometry_v67 import audit
from coherent_reduction_barrier import lift
from fourier_parity_tail import reduce_tail
from promise_grid import promise_certificate
from residual_summaries import coherent_summary, restricted
from shared_value_messages import coherent_tables, decide, prepare


SOURCE = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)]


def phase_word(*wires):
    return [('H', wires[-1]), (('X', 'CX', 'CCX')[len(wires)-1], *wires),
            ('H', wires[-1])]


def small_oracles():
    sources = [(SOURCE, 2), (SOURCE + [('X', 2)], 2), ([], 37),
               ([('H', 25), ('CX', 25, 37), ('H', 25), ('CCX', 25, 37, 14)], 14)]
    for source, out in sources:
        expected = reference(source, out)[0]
        for quad in (False, True):
            gates, output = lift(source, out, 2 if quad else 4, quadratic_readout=quad)
            assert reference(gates, output)[0] == expected
            reduced = reduce_tail(gates, output)
            if quad:
                assert reduced is None
            else:
                assert reference(reduced, output)[0] == expected
    # Nonfresh tags and data can be correlated with the measured qubit.
    tags = (0, 1, 2)
    layer = [('H', t) for t in tags]
    readout = [('CX', t, 4) for t in tags]
    bank = [g for pair in combinations(tags, 2) for g in phase_word(*pair)]
    bank += phase_word(0, 3)  # collective derivative is 1 + x_3
    tail = layer + bank + layer + readout
    rng = Random(1227)
    alphabet = [('H', t) for t in range(5)] + [('X', t) for t in range(5)]
    alphabet += [('CX', *rng.sample(range(5), 2)) for _ in range(10)]
    alphabet += [('CCX', *rng.sample(range(5), 3)) for _ in range(10)]
    for _ in range(40):
        prefix = rng.choices(alphabet, k=12)
        gates = prefix + tail
        reduced = reduce_tail(gates, 4)
        assert reduced is not None and reference(reduced, 4)[0] == reference(gates, 4)[0]
    assert reduce_tail(layer + phase_word(0, 1) + layer + readout, 4) is None
    assert reduce_tail(tail + [('CCX', 0, 3, 4)], 4) is None
    assert reduce_tail(tail + [('CX', 0, 4)], 4) is None


def check_compiled_structure(n, quad):
    gates, out = lift(SOURCE, 2, n, quadratic_readout=quad)
    forward = cone(cancel_involutions(gates), out)
    expanded = phase_gates(forward + [('Z', out)] + forward[::-1])
    last = {g[1]:i for i, g in enumerate(expanded) if g[0] == 'H'}
    labels = defaultdict(list)
    count = 0
    for i, gate in enumerate(expanded):
        if gate[0] == 'H' and i != last[gate[1]]:
            labels[gate[1]].append(1 << count)
            count += 1
    phase, variables, _ = decision_polynomial(gates, out)
    assert variables.bit_count() == count
    vertices = range(3, 3+n)
    assert all(len(labels[i]) == 1 for i in vertices)
    principal = [labels[i][0] for i in vertices]
    data = sum(principal)
    private = {}
    for edge, (i, j) in enumerate(combinations(vertices, 2)):
        tags = labels[vertices.stop + (6 if quad else 1)*edge]
        pair = labels[i][0] | labels[j][0]
        assert len(tags) == 3 and all((pair | t) in phase for t in (tags[0], tags[-1]))
        private[pair] = tags[0]
    if n == 4:
        for bit in bitlist(variables):
            plan = prepare({term & ~bit for term in phase}, variables ^ bit)
            assert plan.max_pins >= n-2
    # Restrict nonvertex axes independently for a cross-cut matching. Read the
    # quadratic coefficients from the actual phase, allowing a fixed background.
    other = variables ^ data
    background = {term for term in restricted(phase, other, 0) if term.bit_count() == 2}
    rng = Random(31)
    for _ in range(3):
        rng.shuffle(principal)
        k = n//2
        matching = {u | v for u, v in zip(principal[:k], principal[k:])}
        ones = sum(private[e] for e in matching ^ background)
        reduced = restricted(phase, other, ones)
        assert {term for term in reduced if term.bit_count() >= 2} == matching
        if n <= 6:
            mask = sum(principal[:k])
            summaries = {frozenset(restricted(reduced, mask, sum(bits)))
                         for size in range(k+1) for bits in combinations(principal[:k], size)}
            assert len(summaries) == 1 << k
    if n == 32:
        budget = checked_budget(gates, 4, None)
        assert min(1 << (n-2), 1 << (n//2)) > budget
        print(f'{n} vertices, quadratic={quad}, {len(gates)} gates, budget {budget}, '
              f'at least {1 << (n//2)} residuals')


def actual_routes():
    for flip, expected in [(False, Fraction(1, 4)), (True, Fraction(3, 4))]:
        source = SOURCE + [('X', 2)]*flip
        gates, out = lift(source, 2, 10)
        budget = checked_budget(gates, 4, None)
        assert promise_certificate(gates, out) is None
        assert coherent_tables(gates, out, budget).label == 'UNRESOLVED'
        assert coherent_summary(gates, out, budget) is None
        assert reduce_tail(gates, out) == source
        result = decide(gates, out)
        assert result.lower == result.upper == audit(gates, out).probability == expected
        gates, out = lift(source, 2, 4, quadratic_readout=True)
        assert reduce_tail(gates, out) is None and audit(gates, out).probability == expected
        result = decide(gates, out)
        assert result.lower == result.upper == expected
    gates, out = lift(SOURCE, 2, 6, quadratic_readout=True)
    assert promise_certificate(gates, out) is None
    assert coherent_tables(gates, out, 32).label == 'UNRESOLVED'
    assert coherent_summary(gates, out, 32) is None
    assert decide(gates, out, branch_budget=32).lower == Fraction(1, 4)


if __name__ == '__main__':
    small_oracles()
    for mode in (False, True):
        for size in (4, 6, 32):
            check_compiled_structure(size, mode)
    actual_routes()
    print('Exact simulators, Fourier rewrite, compiled cubics, cut matchings and solver routes agree.')
