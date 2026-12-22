"""Exact independent checks and reproducible coverage comparisons."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
from random import Random
import json

from bqp_experiment_v5 import random_circuit, reference
from cancellation_geometry_v75 import decide as archived
from commuting_core import bounded_cover, compile_frame, conflict_edges, decide, matching, solve
from coverage_reduction import lift
from support_reduction import decide as previous


def mixed_dot(m, defect=True, complement=False):
    """Measure the discrepancy between two dot products in dual linear bases."""
    rng = Random(42)
    gates = [('H', q) for q in range(1, 2*m+1+2*defect)]
    gates += [('CCX', 1+i, 1+m+i, 0) for i in range(m)]
    gates.append(('H', 0))
    for _ in range(3*m):
        a, b = rng.sample(range(m), 2)
        gates.extend([('CX', 1+a, 1+b), ('CX', 1+m+b, 1+m+a)])
    if defect:
        gates.append(('CCX', 2*m+1, 2*m+2, 1))
    for i in range(m-1):
        a, b = 1+i, 1+m+i
        gates.extend([('H', b), ('CCX', 0, a, b), ('H', b)])
    gates.append(('H', 0))
    if complement:
        gates.append(('X', 0))
    return gates


def nonlinear_chain(m, complement=False):
    """At stage j, compute u_j AND (v_j XOR previous), with fresh fair u_j,v_j."""
    gates = []
    for j in range(m):
        u, v, target = 3*j, 3*j+1, 3*j+2
        gates.extend([('H', u), ('H', v)])
        if j:
            gates.append(('CX', u-1, v))
        gates.append(('CCX', u, v, target))
    if complement:
        gates.append(('X', target))
    return gates, target


def random_checks():
    rng = Random(17)
    counts = Counter()
    for _ in range(220):
        n = rng.randrange(3, 7)
        gates = random_circuit(n, rng.randrange(5, 24), rng)
        output, initial = rng.randrange(n), rng.randrange(1 << n)
        result = solve(gates, output, initial, max_defects=2)
        counts[result.method] += 1
        if result.label != 'UNRESOLVED':
            assert result.lower == result.upper == reference(gates, output, initial)[0]
    # Gate aliases, sparse site labels, empty circuits and nonzero basis inputs.
    g = [('H', 7), ('TOFFOLI', 7, 9, 23), ('CNOT', 9, 7)]
    for gates in ([], g):
        for output in (7, 9, 23):
            assert solve(gates, output, 1 << 9).lower == reference(gates, output, 1 << 9)[0]
    print('Seeded small circuits:', dict(counts))


def source_checks():
    for defect in (False, True):
        for complement in (False, True):
            g = mixed_dot(6, defect, complement)
            p = Fraction(5, 16) if defect else Fraction(1, 4)
            p = 1-p if complement else p
            assert reference(g)[0] == p
            assert previous(g).label == 'UNRESOLVED'
            assert solve(g).lower == decide(g).lower == p
            assert solve(g, max_defects=0).label == ('UNRESOLVED' if defect else ('YES' if complement else 'NO'))
            print('Dot-product circuit:', len(g), 'gates, p =', p, 'previous unresolved')
    assert archived(mixed_dot(6)).lower == Fraction(5, 16)
    large = mixed_dot(30)
    assert len(large) == 362 and previous(large).label == 'UNRESOLVED'
    assert solve(large).lower == Fraction(5, 16)
    print('63-wire dot-product circuit: 362 gates, p = 5/16, previous unresolved')
    for m in (2, 7, 24):
        for complement in (False, True):
            g, o = nonlinear_chain(m, complement)
            axes, _, _ = compile_frame(g, o)
            edges = conflict_edges(axes)
            assert edges == [(i, i+1) for i in range(m-1)]
            assert len(matching(edges)) == m//2
            if m <= 7:
                assert reference(g, o)[0] == (Fraction(3, 4) if complement else Fraction(1, 4))
            else:
                assert solve(g, o).label == 'UNRESOLVED'
    print('Connected path family: exact minimum covers checked from the edge lists.')


def large_checks():
    folder = Path(__file__).parent
    for filename, expected in [('quadratic_sector_witness.json', 46), ('coverage_reduction_witness.json', 53)]:
        v = json.loads((folder/filename).read_text())
        axes, _, _ = compile_frame(v['gates'], v['output'])
        edges = conflict_edges(axes)
        cert = matching(edges)
        assert len(cert) == expected and len({u for e in cert for u in e}) == 2*expected
        assert solve(v['gates'],v['output']).label == 'UNRESOLVED'
        if filename == 'coverage_reduction_witness.json':
            assert decide(v['gates'], v['output']).label == 'UNRESOLVED'
        print(filename, 'disjoint conflict edges:', len(cert))
    for suffix in ([], [('X', 2)]):
        src = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)] + suffix
        for m in (5, 17):
            g, t = lift(src, 2, cells=m, phase_links=True)
            triples, _, _ = compile_frame(g, t)
            # Each ordinary cell's Toffoli into d conflicts with its correction into t.
            # The preparation and correction triples survive backwards pruning in these fixtures.
            edges = set(conflict_edges(triples))
            for j in range(m):
                assert (2*j, len(triples)-m-2+j) in edges
            assert bounded_cover(list(edges), 0) is None
            if m == 17:
                assert solve(g, t).label == 'UNRESOLVED'
    print('Linked lifts: disjoint preparation/correction conflicts checked for both promises.')


if __name__ == '__main__':
    random_checks()
    source_checks()
    large_checks()
