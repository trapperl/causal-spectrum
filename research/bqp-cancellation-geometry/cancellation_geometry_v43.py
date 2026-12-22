"""R43. Certified decisions for a single phase oracle followed by parity readout.

Run python cancellation_geometry_v43.py. The solver receives (gates, output),
with all wires initially zero. Certificates use physical wire IDs and exact
rational intervals. See the round's README section for the accepted grammar.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import normalize, reference
from cancellation_geometry_v41 import density_interval, quantum_verifier
from cancellation_geometry_v42 import Unsupported, extract, holds


@dataclass(frozen=True)
class Certificate:
    phase: tuple       # Width-three CNF for F in the original data coordinates
    equal_record: tuple  # CNF for E(x): record(x) == record(x XOR shift)
    shift: frozenset
    complemented: bool


def record_equality(records, shift):
    clauses = []
    for controls in records:
        for bits in product((0, 1), repeat=len(controls)):
            original = all(bits)
            shifted = all(bit ^ (wire in shift) for wire, bit in zip(controls, bits))
            if original != shifted:
                clauses.append(tuple(-(wire+1) if bit else wire+1
                                     for wire, bit in zip(controls, bits)))
    return tuple(clauses)


def at_marker(gates, output, middle):
    prefix = gates[:middle]
    split = next((i for i, gate in enumerate(prefix) if gate[0] != 'H'), len(prefix))
    data = {gate[1] for gate in prefix[:split]}
    compute = prefix[split:]
    if len(data) != split or any(g[0] == 'H' for g in compute):
        raise Unsupported("expected independent Hadamards followed by classical computation")
    index = middle + 3
    if gates[index:index+len(compute)] != compute[::-1]:
        raise Unsupported("could not certify uncomputation by gate reversal")
    index += len(compute)
    targets = set()
    records = []
    while index < len(gates) and gates[index][0] != 'H':
        _, *controls, target = gates[index]
        if target in data or target in targets or not data.issuperset(controls):
            raise Unsupported("record must write a fresh bit using only data controls")
        targets.add(target)
        records.append(tuple(controls))
        index += 1

    recombined = set()
    while index < len(gates) and gates[index][0] == 'H':
        wire = gates[index][1]
        if wire in recombined:
            raise Unsupported("repeated recombination wire")
        recombined.add(wire)
        index += 1
    if not recombined or not data.issuperset(recombined):
        raise Unsupported("expected recombination on data")
    shift = {output}
    complemented = False
    for name, *wires in reversed(gates[index:]):
        if name not in ('CX', 'X'):
            raise Unsupported("readout must be affine")
        if wires[-1] in shift:
            if name == 'X':
                complemented = not complemented
            else:
                shift.symmetric_difference_update({wires[0]})
    if not shift <= recombined:
        raise Unsupported("readout must be a parity of recombined wires")
    # extract() retains physical input coordinates, unlike R42's optional
    # permutation shortcut. This matters when the same shift is applied to F.
    phase = extract(prefix, gates[middle][1]).clauses
    return Certificate(phase, record_equality(records, shift), frozenset(shift), complemented)


def recover(circuit, output):
    gates = normalize(circuit, output, 0)
    for i, (first, *wires) in enumerate(gates[:-2]):
        if first != 'H':
            continue
        wire = wires[0]
        if gates[i+1] == ('X', wire) and gates[i+2] == ('H', wire):
            try:
                return at_marker(gates, output, i)
            except Unsupported:
                continue
    raise Unsupported("no supported phase, uncomputation and parity readout found")


def solve(circuit, output):
    cert = recover(circuit, output)
    shifted = tuple(tuple(-lit if abs(lit)-1 in cert.shift else lit for lit in clause)
                    for clause in cert.phase)
    equal = cert.equal_record
    active = equal + cert.phase

    def interval(clauses):
        return density_interval(clauses, Fraction(1, 32))[:2]

    e0, e1 = interval(equal)
    a0, a1 = interval(active)
    b0, b1 = interval(active + shifted)
    lo = max(0, Fraction(1-e1, 2) + 2*(a0-b1))
    hi = min(1, Fraction(1-e0, 2) + 2*(a1-b0))
    if cert.complemented:
        lo, hi = 1-hi, 1-lo
    assert 0 <= lo <= hi <= 1 and hi-lo <= Fraction(9, 64)
    return cert, lo, hi


def promise_decision(lo, hi):
    if hi < Fraction(2, 3) and lo > Fraction(1, 3):
        return "outside promise"
    if hi < Fraction(2, 3):
        return "NO"
    if lo > Fraction(1, 3):
        return "YES"
    raise ValueError("interval does not resolve the promise")


def experiment(formula, n, shift, records=(), inert=False, complement=False):
    gates, predicate = quantum_verifier(formula, n)
    initial, compute = gates[:n], gates[n:]
    free = 1 + max(w for gate in gates for w in gate[1:])
    marked = free if inert else predicate
    circuit = initial + compute + [('H', marked), ('X', marked), ('H', marked)] + compute[::-1]
    for i, controls in enumerate(records, 1):
        name = ('X', 'CX', 'CCX')[len(controls)]
        circuit.append((name, *controls, free+i))
    circuit.extend(('H', i) for i in range(n))
    output = shift[0]
    circuit.extend(('CX', i, output) for i in shift[1:])
    if complement:
        circuit.append(('X', output))
    return circuit, output


def direct(formula, n, shift, records, inert=False):
    # Independent sum over input pairs; used only in tests.
    twice = 0
    for label in range(1 << n):
        a = {i: bool(label & (1 << i)) for i in range(n)}
        b = {i: val ^ (i in shift) for i, val in a.items()}
        visible = all(all(a[i] for i in cs) == all(b[i] for i in cs) for cs in records)
        flip = not inert and holds(formula, a) != holds(formula, b)
        twice += (2*flip if visible else 1)
    return Fraction(twice, 2 << n)


def checks():
    rng = Random(4301)
    for trial in range(96):
        n = rng.randint(1, 6)
        formula = [tuple(rng.choice((-1, 1))*rng.randint(1, n)
                         for _ in range(rng.randint(0 if trial % 5 == 0 else 1, 3)))
                   for _ in range(rng.randint(0, 8))]
        shift = rng.sample(range(n), rng.randint(1, n))
        records = [tuple(rng.sample(range(n), rng.randint(0,min(2,n))))
                   for _ in range(rng.randrange(4))]
        inert, complement = trial % 7 == 0, trial % 3 == 0
        circuit, out = experiment(formula, n, shift, records, inert, complement)
        cert, lo, hi = solve(circuit, out)
        exact = direct(formula, n, shift, records, inert)
        if complement:
            exact = 1-exact
        assert reference(circuit, out)[0] == exact
        assert lo <= exact <= hi and cert.shift == frozenset(shift)
        if exact <= Fraction(1, 3):
            assert promise_decision(lo, hi) == "NO"
        if exact >= Fraction(2, 3):
            assert promise_decision(lo, hi) == "YES"
    print("96 interference circuits matched paired-input sums and exact statevectors")
    for records, inert, expected in [((),True,0), ((),False,1),
                                      (((0,1),),False,Fraction(3,4)),
                                      (((0,),),False,Fraction(1,2))]:
        circuit, out = experiment([(1,)], 2, [0], records, inert)
        cert, lo, hi = solve(circuit, out)
        assert reference(circuit, out)[0] == lo == hi == expected
        print("phase active", not inert, "records", records, "p", expected)

    # Alter one uncomputation gate: the solver must not silently assume cleanup.
    circuit, out = experiment([(1,2)], 2, [0])
    middle = next(i for i in range(len(circuit)-2)
                  if circuit[i][0] == 'H' and circuit[i+1] == ('X', circuit[i][1])
                  and circuit[i+2] == circuit[i])
    broken = circuit[:middle+3] + circuit[middle+4:]
    try:
        recover(broken, out)
    except Unsupported:
        print("declined a circuit with an unverified inverse")
    else:
        raise AssertionError("accepted broken inverse control")

    n = 3000
    formula = [(1,)] + [(2,3,i) for i in range(4,n+1)]
    for inert in (False, True):
        circuit, out = experiment(formula, n, [0], inert=inert)
        cert, lo, hi = solve(circuit, out)
        exact = 0 if inert else Fraction(3,4) + Fraction(1,2**(n-1))
        assert lo <= exact <= hi
        print("large", "inert" if inert else "active", len(circuit), len(cert.phase),
              float(lo), float(hi), promise_decision(lo, hi))


if __name__ == '__main__':
    checks()
