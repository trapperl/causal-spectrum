"""R42: recover and decide width-three output predicates from a gate list.

Input state is all zero. The only inputs to solve() are the gates and output
wire. Run this file to reproduce the controls and 3,000-input experiments.
"""
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import cone, normalize, reference
from cancellation_geometry_v41 import density_interval, quantum_verifier


class Unsupported(ValueError):
    """The supplied gates do not yield a certificate by this procedure."""


@dataclass(frozen=True)
class LocalTable:
    wires: tuple
    ones: int  # Bit i is the value on assignment i, low wire first.

    def complement(self):
        return LocalTable(self.wires, self.ones ^ ((1 << (1 << len(self.wires))) - 1))

    def extend(self, wires):
        positions = [wires.index(wire) for wire in self.wires]
        result = 0
        for label in range(1 << len(wires)):
            index = sum(((label >> p) & 1) << i for i, p in enumerate(positions))
            result |= ((self.ones >> index) & 1) << label
        return result


class Graph:
    """Positive node IDs, negation by sign, and 1 for true."""
    def __init__(self):
        self.tables = [None, LocalTable((), 1)]
        self.children = {}
        self.pairs = {}

    def input(self, wire):
        node = len(self.tables)
        self.tables.append(LocalTable((wire,), 2))
        return node

    def table(self, edge):
        table = self.tables[abs(edge)]
        return table.complement() if table is not None and edge < 0 else table

    def both(self, a, b):
        if a == -1 or b == -1 or a == -b:
            return -1
        if a == 1 or a == b:
            return b
        if b == 1:
            return a
        pair = tuple(sorted((a, b)))
        if pair in self.pairs:
            return self.pairs[pair]
        left, right = self.table(a), self.table(b)
        table = None
        if left is not None and right is not None:
            wires = tuple(sorted(set(left.wires) | set(right.wires)))
            if len(wires) <= 3:
                table = LocalTable(wires, left.extend(wires) & right.extend(wires))
                if table.ones == 0:
                    return -1
                if table.complement().ones == 0:
                    return 1
        node = len(self.tables)
        self.pairs[pair] = node
        self.children[node] = pair
        self.tables.append(table)
        return node

    def xor(self, a, b):
        if a == -1:
            return b
        if b == -1:
            return a
        return -self.both(-self.both(a, -b), -self.both(-a, b))

    def clauses(self, root):
        pending = [root]
        visited = set()
        result = []
        while pending:
            edge = pending.pop()
            if edge in visited:
                continue
            visited.add(edge)
            table = self.table(edge)
            if table is not None:
                # One clause per false row, excluding just that row.
                for label in range(1 << len(table.wires)):
                    if not table.ones & (1 << label):
                        result.append(tuple(-(w+1) if label & (1 << i) else w+1
                                            for i, w in enumerate(table.wires)))
            elif edge > 0:
                pending.extend(self.children[edge])
            else:
                raise Unsupported("negated subexpression spans more than three inputs")
        return tuple(result)


@dataclass(frozen=True)
class Certificate:
    inputs: tuple  # Independent uniform wire values after the recorded input permutation.
    clauses: tuple  # Literals use signed (physical wire ID + 1).
    graph_nodes: int
    input_permutation: tuple


def extract(gates, output, permutation=()):
    graph = Graph()
    state = {}
    touched = set()
    inputs = []
    for name, *wires in cone(gates, output):
        target = wires[-1]
        value = state.get(target, -1)
        if name == 'H':
            if target in touched:
                raise Unsupported("Hadamard on a previously touched live wire")
            inputs.append(target)
            value = graph.input(target)
        elif name == 'X':
            value = -value
        else:
            control = state.get(wires[0], -1)
            if name == 'CCX':
                control = graph.both(control, state.get(wires[1], -1))
            value = graph.xor(value, control)
        state[target] = value
        touched.update(wires)
    clauses = graph.clauses(state.get(output, -1))
    return Certificate(tuple(inputs), clauses, len(graph.tables)-1, tuple(permutation))


def recover(gates, output):
    gates = normalize(gates, output, 0)
    try:
        return extract(gates, output)
    except Unsupported:
        # A permutation of an entire uniform register preserves its distribution
        # (and fixes its equal-amplitude state). Keep the permutation as a witness
        # of how the certificate variables are related to the original H outcomes.
        uniform = set()
        start = 0
        while start < len(gates) and gates[start][0] == 'H':
            wire = gates[start][1]
            if wire in uniform:
                break
            uniform.add(wire)
            start += 1
        end = start
        while end < len(gates):
            name, *wires = gates[end]
            if name == 'H' or not uniform.issuperset(wires):
                break
            end += 1
        if start == end:
            raise
        return extract(gates[:start] + gates[end:], output, gates[start:end])


def solve(gates, output):
    certificate = recover(gates, output)
    lo, hi, nodes = density_interval(certificate.clauses)
    if hi < Fraction(2, 3) and lo > Fraction(1, 3):
        decision = 'outside promise'
    elif hi < Fraction(2, 3):
        decision = 'NO'
    elif lo > Fraction(1, 3):
        decision = 'YES'
    else:
        raise AssertionError("interval too wide for the promise")
    return certificate, lo, hi, decision, nodes


def holds(clauses, assignment):
    return all(any(assignment[abs(lit)-1] == (lit > 0) for lit in clause)
               for clause in clauses)


def check_formula(formula, n, rng):
    gates, output = quantum_verifier(formula, n)
    correct = Fraction(sum(holds(formula, {i: bool(label & (1 << i)) for i in range(n)})
                           for label in range(1 << n)), 1 << n)
    # Change wire names, H order and Toffoli control order. Insert clean CX
    # copies on literals, so this circuit no longer matches the original template.
    wires = sorted({output} | {w for gate in gates for w in gate[1:]})
    ids = list(range(len(wires)))
    rng.shuffle(ids)
    mapping = dict(zip(wires, ids))
    mixed = []
    fresh = len(ids)
    prefix = gates[:n]
    rng.shuffle(prefix)
    for gate in prefix + gates[n:]:
        name, *ws = gate
        ws = [mapping[w] for w in ws]
        if name == 'CCX':
            if rng.randrange(2):
                ws[0], ws[1] = ws[1], ws[0]
            if rng.randrange(3) == 0:
                mixed.append(('CX', ws[0], fresh))
                ws[0] = fresh
                fresh += 1
        mixed.append((name, *ws))
    for circuit, out, permutation in ((gates, output, {w:w for w in wires}),
                                      (mixed, mapping[output], mapping)):
        cert, lo, hi, decision, _ = solve(circuit, out)
        for label in range(1 << n):
            assignment = {i: bool(label & (1 << i)) for i in range(n)}
            renamed = {permutation[i]: val for i, val in assignment.items()}
            assert holds(cert.clauses, renamed) == holds(formula, assignment)
        assert reference(circuit, out)[0] == correct
        assert lo <= correct <= hi and hi-lo <= Fraction(1, 7)
        if correct <= Fraction(1, 3):
            assert decision == 'NO'
        if correct >= Fraction(2, 3):
            assert decision == 'YES'


def run_checks():
    rng = Random(4201)
    cases = [((), 0), (((),), 0), (((1,), (-1,)), 1),
             (((1,-1,2), (2,2)), 2)]
    for _ in range(80):
        n = rng.randint(1, 6)
        formula = tuple(tuple(rng.choice((-1,1))*rng.randint(1,n)
                              for _ in range(rng.randint(1,3)))
                        for _ in range(rng.randint(1,8)))
        cases.append((formula,n))
    for formula, n in cases:
        check_formula(formula, n, rng)
    print(f"{2*len(cases)} circuits; {2*sum(1 << n for _,n in cases)} assignment checks")

    # A non-template circuit: (a XOR b) AND (c XOR d). Test the extracted
    # predicate pointwise, since correct density alone could hide a wrong formula.
    gates = [('H', i) for i in range(4)] + [('CX',0,1), ('CX',2,3), ('CCX',1,3,4)]
    cert, lo, hi, decision, _ = solve(gates, 4)
    for label in range(16):
        a = {i: bool(label & (1 << i)) for i in range(4)}
        assert holds(cert.clauses, a) == ((a[0] ^ a[1]) and (a[2] ^ a[3]))
    assert lo <= reference(gates,4)[0] == Fraction(1,4) <= hi and decision == 'NO'
    for circuit, out in [([('H',0),('H',0)], 0),
                         ([('H',i) for i in range(4)] +
                          [('CCX',0,1,4), ('CCX',2,3,5), ('CCX',4,5,6), ('X',6)], 6)]:
        try:
            recover(circuit, out)
        except Unsupported as exc:
            print(f"declined: {exc}")
        else:
            raise AssertionError("expected unsupported control")
    # Mix five independent H inputs into a clause variable. The mixed
    # expression exceeds the table width in the original input coordinates.
    formula = ((1,2,3), (1,2,4), (1,2,5))
    circuit, out = quantum_verifier(formula, 5)
    scramble = [('CCX',3,4,0), ('CX',2,0), ('CX',1,0)]
    mixed = circuit[:5] + scramble + circuit[5:]
    cert, lo, hi, decision, _ = solve(mixed, out)
    assert cert.input_permutation == tuple(scramble) and decision == 'YES'
    for label in range(32):
        values = {i: bool(label & (1 << i)) for i in range(5)}
        for _, *controls, target in scramble:
            values[target] ^= all(values[c] for c in controls)
        assert holds(cert.clauses, values) == holds(formula, values)
    exact = reference(mixed, out)[0]
    assert lo <= exact == Fraction(25,32) <= hi
    print(f"mixed coordinates: {len(cert.input_permutation)} gates absorbed; p={exact}")
    for name, clauses, exact in [
        ('disjoint', [(i,i+1,i+2) for i in range(1,3001,3)], Fraction(7,8)**1000),
        ('shared', [(1,2,i) for i in range(3,3001)], Fraction(3,4)+Fraction(1,2**3000)),
    ]:
        circuit, out = quantum_verifier(clauses, 3000)
        cert, lo, hi, decision, nodes = solve(circuit, out)
        assert lo <= exact <= hi and hi-lo <= Fraction(1,7)
        print(name, len(circuit), cert.graph_nodes, len(cert.clauses),
              float(lo), float(hi), decision, nodes)


if __name__ == '__main__':
    run_checks()
