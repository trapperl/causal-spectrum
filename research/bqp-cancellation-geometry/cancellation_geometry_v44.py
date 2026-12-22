"""R44. Two phase oracles, one middle Hadamard layer, final parity readout.

solve() takes a gate list and output wire. No oracle formulas or data-wire
labels are passed to the solver. All wires start at zero. Run for self-checks.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import normalize, reference
from cancellation_geometry_v41 import normalize as normalize_formula, restrict, quantum_verifier
from cancellation_geometry_v42 import Unsupported, extract
from cancellation_geometry_v43 import promise_decision


def h_layer(gates, data):
    return (len(gates) == len(data) and all(g[0] == 'H' for g in gates)
            and {g[1] for g in gates} == data)


def readout_shift(tail, output, data):
    shift = {output}
    offset = False
    for gate in reversed(tail):
        name, *wires = gate
        if name not in ('CX', 'X'):
            raise Unsupported("expected affine readout")
        if wires[-1] in shift:
            if name == 'X':
                offset = not offset
            else:
                shift.symmetric_difference_update({wires[0]})
    if not shift <= data:
        raise Unsupported("parity includes workspace")
    return shift, offset


def phase_blocks(circuit, output):
    """Yield verified layouts before interpreting either classical phase predicate."""
    gates = normalize(circuit, output, 0)
    markers = [i for i, gate in enumerate(gates[:-2]) if gate[0] == 'H'
               and gates[i+1] == ('X', gate[1]) and gates[i+2] == gate]
    for first in markers:
        n = next((i for i in range(first) if gates[i][0] != 'H'), first)
        data = {g[1] for g in gates[:n]}
        compute = gates[n:first]
        middle = first + 3 + len(compute)
        if (not n or len(data) != n or any(g[0] == 'H' for g in compute)
                or gates[first+3:middle] != compute[::-1]
                or not h_layer(gates[middle:middle+n], data)):
            continue
        for second in markers:
            if second < middle+n:
                continue
            oracle = gates[middle+n:second]
            end = second + 3 + len(oracle)
            if (any(g[0] == 'H' for g in oracle) or gates[second+3:end] != oracle[::-1]
                    or not h_layer(gates[end:end+n], data)):
                continue
            try:
                shift, offset = readout_shift(gates[end+n:], output, data)
            except Unsupported:
                continue
            yield sorted(data), gates[:first], gates[first][1], oracle, gates[second][1], shift, offset


def recover(circuit, output):
    for data, prefix, marker, oracle, second_marker, shift, offset in phase_blocks(circuit, output):
        try:
            clauses = extract(prefix, marker).clauses
        except Unsupported:
            continue
        return data, clauses, oracle, second_marker, shift, offset
    raise Unsupported("two certified compute-phase-uncompute blocks and a supported first predicate required")


@dataclass
class Spectrum:
    amplitudes: dict
    approximate: bool
    leaves: int


def compress(clauses, indices):
    # (-1)^F = 1 - 2F. Every retained true leaf is an indicator of a subcube.
    amplitudes = {0: Fraction(1)}
    approximate = False
    leaves = 0

    def visit(current, path):
        nonlocal approximate, leaves
        if () in current:
            leaves += 1
            return
        if not current:
            leaves += 1
            terms = [(0, Fraction(-2, 1 << len(path)))]
            for wire, value in path:
                bit = 1 << indices[wire-1]
                terms += [(mask | bit, -weight if value else weight) for mask, weight in terms]
            for mask, weight in terms:
                amplitudes[mask] = amplitudes.get(mask, 0) + weight
            return
        cover = set()
        upper = Fraction(1)
        for clause in current:
            wires = {abs(lit) for lit in clause}
            if cover.isdisjoint(wires):
                cover.update(wires)
                upper *= 1 - Fraction(1, 1 << len(wires))
                if upper <= Fraction(1, 1024):
                    approximate = True
                    leaves += 1
                    return
        order = sorted(cover)
        for values in product((False, True), repeat=len(order)):
            assignment = dict(zip(order, values))
            visit(restrict(current, assignment), path + tuple(assignment.items()))

    visit(normalize_formula(clauses), ())
    kept = {mask: value for mask, value in amplitudes.items() if value}
    assert sum(value*value for value in kept.values()) == 1
    return Spectrum(kept, approximate, leaves)


def phase_value(gates, marked, ones):
    for _, *controls, target in gates:
        if all(w in ones for w in controls):
            ones.symmetric_difference_update({target})
    return marked in ones


def solve(circuit, output):
    data, clauses, oracle, marked, shift, offset = recover(circuit, output)
    indices = {w:i for i, w in enumerate(data)}
    spectrum = compress(clauses, indices)
    translation = sum(1 << indices[w] for w in shift)
    signed = {}
    for y, amplitude in spectrum.amplitudes.items():
        inputs = {w for i,w in enumerate(data) if y & (1 << i)}
        signed[y] = -amplitude if phase_value(oracle, marked, inputs) else amplitude
    expectation = sum(v*signed.get(y ^ translation, 0) for y,v in signed.items())
    p = Fraction(1 + (expectation if offset else -expectation), 2)
    radius = Fraction(1,16) if spectrum.approximate else 0
    return max(0, p-radius), min(1, p+radius), spectrum


def make_circuit(n, formula, second_terms, shift, offset=False):
    prefix, first_mark = quantum_verifier(formula, n)
    hs = prefix[:n]
    compute = prefix[n:]
    free = 1 + max(w for gate in prefix for w in gate[1:])
    oracle = []
    for term in second_terms:
        if len(term) <= 2:
            oracle.append((('X','CX','CCX')[len(term)], *term, free))
        else:
            a,b,c = term
            oracle.extend([('CCX',a,b,free+1), ('CCX',free+1,c,free),
                           ('CCX',a,b,free+1)])
    def mark(w):
        return [('H',w), ('X',w), ('H',w)]
    gates = (hs + compute + mark(first_mark) + compute[::-1] + hs
             + oracle + mark(free) + oracle[::-1] + hs)
    output = shift[0]
    gates.extend(('CX',w,output) for w in shift[1:])
    if offset:
        gates.append(('X',output))
    return gates, output


def dense_case(n, flip):
    # F=(x0 AND x1) OR (all tail bits); every input is relevant.
    formula = [(w, i) for i in range(3,n+1) for w in (1,2)]
    terms = [(0,1)] + [(0,i,i+1) for i in range(2,n,2)]
    if flip:
        terms.append((0,))
    return make_circuit(n, formula, terms, [0])


def walsh(values):
    values = list(values)
    step = 1
    while step < len(values):
        for block in range(0,len(values),2*step):
            for j in range(block,block+step):
                a,b = values[j],values[j+step]
                values[j],values[j+step] = a+b,a-b
        step *= 2
    return values


def exact_dense_probability(n):
    # Full Fourier transform for the unflipped dense control, independent of
    # both the decision tree and the circuit simulator. Normalize only at the end.
    size = 1 << n
    tail = size-4
    values = walsh(-1 if (x & 3 == 3 or x & tail == tail) else 1 for x in range(size))
    even = sum(1 << j for j in range(2,n,2))
    for y in range(size):
        if (y & 1) and (((y >> 1) ^ (even & y & (y >> 1)).bit_count()) & 1):
            values[y] *= -1
    numerator = sum(a*values[y ^ 1] for y,a in enumerate(values))
    return Fraction(size*size-numerator, 2*size*size)


def checks():
    rng = Random(4401)
    for i in range(80):
        n = rng.randint(1,6)
        formula = [tuple(rng.choice((-1,1))*rng.randint(1,n) for _ in range(rng.randint(1,3)))
                   for _ in range(rng.randrange(8))]
        terms = [tuple(rng.sample(range(n),rng.randint(0,min(3,n))))
                 for _ in range(rng.randrange(9))]
        circuit, out = make_circuit(n, formula, terms, rng.sample(range(n), rng.randint(1,n)), i%2)
        lo, hi, _ = solve(circuit, out)
        assert lo == reference(circuit, out)[0] == hi
    print("80 random two-phase gate lists matched the exact statevector")
    # Analytic large-family check, independent of the compressed solver:
    # the difference from x0*x1 has density 3/2^n. The ideal NO/YES circuit is
    # deterministic, so the wrong-outcome probability is at most 4 times that density.
    for n in (6, 14, 34, 130, 1026):
        independent = exact_dense_probability(n) if n <= 14 else None
        for flip in (False, True):
            circuit, out = dense_case(n, flip)
            lo, hi, spectrum = solve(circuit, out)
            if independent is not None:
                exact = 1-independent if flip else independent
                assert lo <= exact <= hi
                print("full Fourier oracle", n, int(flip), exact)
            if n == 6:
                assert lo == reference(circuit,out)[0] == hi
            elif n >= 14:
                ideal = int(flip)
                assert lo <= ideal <= hi
                assert (lo <= 1 - Fraction(12, 1 << n) if flip else hi >= Fraction(12, 1 << n))
                assert promise_decision(lo,hi) == ('YES' if flip else 'NO')
            print(n, int(flip), len(circuit), spectrum.leaves, len(spectrum.amplitudes),
                  spectrum.approximate, float(lo), float(hi))
    # Replace the first predicate by XOR of three disjoint AND pairs, whose
    # sign has a flat spectrum. The existing extractor declines this representation.
    n = 6
    hs = [('H',j) for j in range(n)]
    oracle = [('CCX',j,j+1,n) for j in range(0,n,2)]
    mark = [('H',n),('X',n),('H',n)]
    flat = hs + oracle + mark + oracle[::-1] + hs + mark + hs
    try:
        solve(flat,0)
    except Unsupported:
        print("declined the flat first-phase control")
    else:
        raise AssertionError("unexpected flat first-phase recognition")
    # Check the claimed full Fourier support for the paired quadratic phase
    # and for the second-phase derivative (with its extra linear character).
    for pairs in range(1,7):
        even = sum(1 << (2*j) for j in range(pairs))
        signs = [(-1)**((x & (x>>1) & even).bit_count()%2) for x in range(4**pairs)]
        assert {abs(v) for v in walsh(signs)} == {2**pairs}
        derivative = [(-1)**((x>>1)&1)*signs[x>>2] for x in range(4**(pairs+1))]
        assert sum(bool(v) for v in walsh(derivative)) == 4**pairs
    print("flat-spectrum and exponential-shift controls passed for 1 through 6 pairs")


if __name__ == '__main__':
    checks()
