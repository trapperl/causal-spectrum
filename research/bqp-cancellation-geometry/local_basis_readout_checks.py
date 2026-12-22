"""Verify frame discovery, the physical pullbacks, the archived witness and the obstruction."""
from fractions import Fraction
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import cone, random_circuit, reference
from cancellation_geometry_v69 import Certificate
from coverage_reduction import lift
from local_basis_readout import (
    Analysis, Edge, active_target, basis_chart, binary_model, framed_pull,
    input_probability, longest_frame,
)
from quadratic_sector_checks import mixed_reference
from reachable_readout import decide as previous
from reachable_readout_checks import rotated_tail


def walsh(column, mask):
    for q in range((len(column)-1).bit_length()):
        bit = 1 << q
        if mask & bit:
            column = [column[x & ~bit] + (-1 if x & bit else 1)*column[x | bit]
                      for x in range(len(column))]
    return column


def gate_checks():
    for n, name in enumerate(('X', 'CX', 'CCX'), 1):
        gate = (name, *range(n))
        target = 1 << (n-1)
        controls = target-1
        size = 1 << n
        for frame in range(size):
            xaxis = active_target(gate, frame)
            columns = []
            for x in range(size):
                initial = walsh([int(y == x) for y in range(size)], frame)
                final = [initial[y ^ target] if y & controls == controls else initial[y]
                         for y in range(size)]
                columns.append(walsh(final, frame))
            monomial = all(sum(bool(c) for c in col) == 1 for col in columns)
            assert monomial == (xaxis.bit_count() <= 1)
            if monomial:
                zaxes = (size-1) ^ xaxis
                for x, col in enumerate(columns):
                    expected = x ^ xaxis if (x & zaxes) == zaxes else x
                    assert abs(col[expected]) == 1 << frame.bit_count()
    print('All local gate matrices checked in every X/Z basis.')


def valid_segment(gates, start, end, frame):
    for i in reversed(range(start, end)):
        g = gates[i]
        if g[0] == 'H':
            frame ^= 1 << g[1]
        elif active_target(g, frame).bit_count() > 1:
            return False
    return True


def readout_probability(gates, wire, axis, bits):
    suffix = [('H', wire)] if axis else []
    return reference(gates+suffix, wire, bits)[0]


def small_checks():
    rng = Random(21412)
    edges = 0
    for j in range(200):
        n = rng.randrange(3, 7)
        gates = random_circuit(n, rng.randrange(4, 24), rng)
        out, bits = rng.randrange(n), rng.randrange(1 << n)
        a = Analysis(gates, out, bits, degree=rng.randrange(1, 4), block_cap=rng.randrange(1, 5))
        axis = j % 2
        end = len(gates)
        start, frame = longest_frame(a.gates, end, a.n, a.out, axis)
        assert (frame >> a.out) & 1 == axis
        assert valid_segment(a.gates, start, end, frame)
        if start:
            assert not any(valid_segment(a.gates, start-1, end, f) for f in range(1 << a.n)
                           if ((f >> a.out) & 1) == axis)
        truth = readout_probability(a.gates, a.out, axis, a.bits)
        for item in a.scan(end, a.out, axis):
            if isinstance(item, Edge):
                other = readout_probability(a.gates[:item.cut], item.wire, item.axis, a.bits)
                assert truth == (1-other if item.flip else other)
                edges += 1
            else:
                assert item.lower == item.upper == truth
    for n in range(1, 7):
        for _ in range(16):
            frame, bits = rng.randrange(1 << n), rng.randrange(1 << n)
            poly = {m for m in range(1 << n) if m.bit_count() <= 2 and rng.randrange(2)}
            all_bits = [x for x in range(1 << n) if ((x ^ bits) & ~frame) == 0]
            hits = sum(sum((x & m) == m for m in poly) % 2 for x in all_bits)
            assert input_probability(poly, frame, bits) == Fraction(hits, len(all_bits))
    for n in (1, 3, 5):
        for _ in range(35):
            clauses = [(rng.randrange(2*n), rng.randrange(2*n)) for _ in range(2*n+1)]
            def satisfies(f):
                return all(any(((f >> (v//2)) & 1) == v % 2 for v in clause) for clause in clauses)
            f = binary_model(n, clauses)
            assert (f is not None) == any(satisfies(v) for v in range(1 << n))
            assert f is None or satisfies(f)
    assert Analysis([], 97, 1 << 97).decide().lower == 1
    assert Analysis([('H', 7), ('CNOT', 7, 80)], 80, 1 << 80).decide().lower == Fraction(1,2)
    print('200 small circuits; exact statevectors verified', edges, 'literal rewrites; 96 quadratic averages checked.')


def forced_frames():
    # A pin on the measured target forces the X endpoint basis of every helper.
    n = 19
    gates = [('CX', q, 0) for q in range(1,n)] + [('H', q) for q in range(1,n)]
    start, frame = longest_frame(gates, len(gates), n, 0, 0)
    assert start == 0 and frame == (1 << n)-2
    # Pulling X_a X_b through CCX(a,b;t) gives incompatible local axes on a and b.
    g = [('CCX', 0, 1, 2), ('H', 0), ('H', 1), ('CX', 0, 1)]
    assert longest_frame(g, len(g), 3, 1, 0)[0] == 1
    # Independently verify the full sign operator on all eight basis columns.
    def toffoli(x):
        return x ^ 4 if x & 3 == 3 else x
    def cnot_ab(x):
        return x ^ 2 if x & 1 else x
    for x in range(8):
        pulled = toffoli(toffoli(x) ^ 3)
        assert pulled == (x ^ 3 ^ (4 if (x & 3) in (0, 3) else 0))
        after_coordinate_change = cnot_ab(toffoli(toffoli(cnot_ab(x)) ^ 3))
        assert after_coordinate_change == (x ^ 1 ^ (0 if x & 2 else 4))


def archived():
    folder = Path(__file__).parent
    v = json.loads((folder/'coverage_reduction_witness.json').read_text())
    source = json.loads((folder/'quadratic_sector_witness.json').read_text())
    base = [tuple(g) for g in source['gates']]
    p = mixed_reference(base, 14, source['output'])
    assert p == Fraction(97576081, 536870912)
    t = v['output']
    gates = rotated_tail([tuple(g) for g in v['gates']], t)
    assert len(gates) == 340 and previous(gates, t).label == 'UNRESOLVED'
    for suffix, label, flip in (([], 'NO', 0), ([('X', t)], 'YES', 1)):
        g = gates + suffix
        a = Analysis(g,t)
        start, frame = longest_frame(a.gates, len(g), a.n, a.out, 0)
        assert start == 0
        poly = frozenset({1 << a.out})
        peak = max_degree = 0
        for i in reversed(range(292, len(g))):
            gate = a.gates[i]
            if gate[0] == 'H':
                frame ^= 1 << gate[1]
            else:
                poly = framed_pull(poly, gate, frame)
            peak = max(peak, len(poly))
            max_degree = max(max_degree, max(m.bit_count() for m in poly))
        reduced = basis_chart(a.history[292], frame).reduce(poly)
        assert reduced == ({1 << 56} ^ ({0} if flip else set()))
        assert peak == 15+flip and max_degree == 3
        assert Edge(292,56,0,flip) in a.scan(len(g), a.out, 0)
        assert cone(g[:292],56) == base
        answer = a.decide()
        truth = 1-p if flip else p
        assert answer.label == label and answer.cut == 292 and answer.lower <= truth <= answer.upper
        print(len(g), 'gates;', peak, 'peak raw terms to cut 292;', label, answer.lower, answer.upper)


def nested():
    for flip in (0,1):
        base = [('H',0),('H',1),('CCX',0,1,2)] + ([('X',2)] if flip else [])
        p = Fraction(3 if flip else 1,4)
        g,t = base,2
        for cells in (2,4,6):
            g,t = lift(g,t,cells=cells,phase_links=True)
            g = rotated_tail(g,t)
        def source_only(prefix,wire,initial):
            if prefix == base and wire == 2 and not initial:
                return Certificate('base',p,p)
            return Certificate('unresolved',Fraction(0),Fraction(1))
        ans = Analysis(g,t).decide(fallback=source_only)
        assert ans.lower == ans.upper == p
        print('Three nested rotated layouts;',len(g),'gates;',ans.label,ans.method)


if __name__ == '__main__':
    gate_checks()
    small_checks()
    forced_frames()
    archived()
    nested()
