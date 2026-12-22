"""R41. Link the R39 chain to bounded-width CNF density and promised decisions.

Run python cancellation_geometry_v41.py from the research directory.
Signed literals use one-based variable indices. The public routines accept
clauses of width at most three. The density bound implements Luca Trevisan's
disjoint-clauses/hitting-set recursion with rational interval endpoints.
"""
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v38 import compile_stream, linear_support, probe_form, qgap


def normalize(clauses):
    result = []
    for clause in clauses:
        if len(clause) > 3 or 0 in clause:
            raise ValueError("expected at most three nonzero signed literals")
        literals = set(clause)
        if not any(-x in literals for x in literals):
            result.append(tuple(dict.fromkeys(clause)))
    return tuple(result)


def phase_chart(clauses, n):
    """One independent R39 product chain per non-tautological clause."""
    clauses = normalize(clauses)
    steps = sum(map(len, clauses))
    inner = len(clauses) + 2 * steps
    terms = set()
    index = 0
    for clause in clauses:
        previous = 1 << index
        index += 1
        for literal in clause:
            if abs(literal) > n:
                raise ValueError("literal outside the label")
            label = 1 << (inner + abs(literal) - 1)
            value, multiplier = 1 << index, 1 << (index + 1)
            index += 2
            terms.add(multiplier | value)
            terms.add(multiplier | previous | label)
            if literal > 0:
                terms.add(multiplier | previous)
            previous = value
        terms.add(previous)
    plan = compile_stream(terms, inner + n, [1 << i for i in range(inner)])
    return plan, inner, 1 << (steps + len(clauses))


def restrict(clauses, assignment):
    result = []
    for clause in clauses:
        if any(assignment.get(abs(x)) == (x > 0) for x in clause):
            continue
        result.append(tuple(x for x in clause if abs(x) not in assignment))
    return result


def density_interval(clauses, epsilon=Fraction(1, 7)):
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must lie strictly between zero and one")
    nodes = 0

    def bound(current):
        nonlocal nodes
        nodes += 1
        if not current:
            return 1, 1
        if () in current:
            return 0, 0
        cover = set()
        upper = Fraction(1)
        for clause in current:
            variables = {abs(x) for x in clause}
            if cover.isdisjoint(variables):
                cover.update(variables)
                upper *= 1 - Fraction(1, 2 ** len(variables))
                if upper <= epsilon:
                    return 0, upper
        # Every clause touches the cover. Each surviving clause loses a literal.
        order = sorted(cover)
        lo = hi = 0
        for bits in product((False, True), repeat=len(order)):
            left, right = bound(restrict(current, dict(zip(order, bits))))
            lo += left
            hi += right
        return Fraction(lo, 2 ** len(order)), Fraction(hi, 2 ** len(order))

    lo, hi = bound(normalize(clauses))
    return lo, hi, nodes


def quantum_verifier(clauses, n):
    """H on each input; reversible classical logic writes the CNF to the output."""
    circuit = [('H', i) for i in range(n)]
    acc = n
    circuit.append(('X', acc))
    free = n + 1
    for clause in normalize(clauses):
        false = free
        free += 1
        circuit.append(('X', false))
        for literal in clause:
            wire = abs(literal) - 1
            if literal > 0:
                circuit.append(('X', wire))
            circuit.append(('CCX', false, wire, free))
            if literal > 0:
                circuit.append(('X', wire))
            false, free = free, free + 1
        circuit.append(('X', false))
        circuit.append(('CCX', false, acc, free))
        acc, free = free, free + 1
    return circuit, acc


def check(clauses, n):
    plan, inner, weight = phase_chart(clauses, n)
    terms = linear_support(plan)
    count = 0
    for label in range(1 << n):
        sat = all(any(bool(label & (1 << (abs(x)-1))) == (x > 0)
                      for x in clause) for clause in clauses)
        stream_label = sum(1 << i for i, axis in enumerate(plan.outer_axes)
                           if axis & (label << inner))
        matrix, linear = probe_form(plan, terms, stream_label)
        assert qgap(matrix, linear, 0) == weight * sat
        count += sat
    exact = Fraction(count, 1 << n)
    circuit, output = quantum_verifier(clauses, n)
    assert reference(circuit, output)[0] == exact
    lo, hi, _ = density_interval(clauses)
    assert lo <= exact <= hi and hi-lo <= Fraction(1, 7)


if __name__ == '__main__':
    controls = [((), 0), (((),), 0), (((1,), (-1,)), 1),
                (((1, -1, 2), (2, 2)), 2)]
    rng = Random(4101)
    for _ in range(64):
        n = rng.randint(1, 6)
        clauses = tuple(tuple(rng.choice((-1, 1)) * rng.randint(1, n)
                              for _ in range(rng.randint(1, 3)))
                        for _ in range(rng.randint(1, 7)))
        controls.append((clauses, n))
    for clauses, n in controls:
        check(clauses, n)
    print(f"{len(controls)} formulas, {sum(2**n for _, n in controls)} label checks passed")
    families = {
        'disjoint triples': [(i, i+1, i+2) for i in range(1, 3001, 3)],
        'shared pair': [(1, 2, i) for i in range(3, 3001)],
    }
    for name, clauses in families.items():
        lo, hi, nodes = density_interval(clauses)
        exact = ((Fraction(7, 8) ** 1000) if name == 'disjoint triples'
                 else Fraction(3, 4) + Fraction(1, 2**3000))
        assert lo <= exact <= hi and hi-lo <= Fraction(1, 7)
        print(f"{name}: [{float(lo):.8f}, {float(hi):.8f}], {nodes} recursion nodes")
