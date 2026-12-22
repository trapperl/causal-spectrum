"""Independent checks for the progress obstruction and its Pauli-query lower bound."""
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import reference
from collective_swap_reduction import collective_swap
from reachable_readout import Analysis
from shared_value_messages import decide


def parity(word):
    return word.bit_count() & 1


def matrix_apply(rows, x):
    return sum(parity(row & x) << i for i, row in enumerate(rows))


def alternating_matrix(m, coefficients):
    rows = [0] * m
    for i in range(m):
        for j in range(i):
            bit = next(coefficients)
            rows[i] |= bit << j
            rows[j] |= bit << i
    return rows


def prefix(rows, b, polarity):
    m = len(rows)
    pivot = (b & -b).bit_length() - 1
    gates = [('H', j) for j in range(m) if j != pivot]
    # Equal-length preparations: X on a fresh plus wire acts as identity.
    toggle = pivot if polarity else (pivot + 1) % m
    gates.append(('X', toggle))
    gates.extend(('CX', j, pivot) for j in range(m) if j != pivot and (b >> j) & 1)
    for i, row in enumerate(rows):
        if (b >> i) & 1:
            gates.append(('X', m+i))
        gates.extend(('CX', j, m+i) for j in range(m) if (row >> j) & 1)
    return gates


def support(rows, b, polarity):
    m = len(rows)
    return {x | ((matrix_apply(rows, x) ^ b) << m) for x in range(1 << m)
            if parity(b & x) == polarity}


def pauli_numerator(labels, displacement, phase):
    # X-before-Z ordering. A Hermitian Y convention only changes a common phase.
    return sum((-1 if parity(phase & x) else 1) for x in labels if x ^ displacement in labels)


def family_checks():
    rng = Random(829101)
    for m in range(2, 9):
        for _ in range(4):
            rows = alternating_matrix(m, (rng.randrange(2) for _ in range(m*m)))
            b = rng.randrange(1, 1 << m)
            suffix = [('CCX', i, m+i, 2*m) for i in range(m)]
            for polarity in (0, 1):
                assert reference(prefix(rows, b, polarity) + suffix, 2*m)[0] == polarity
    # Exhaust all hidden matrices, hyperplanes and two-register Pauli masks at m=3.
    m = 3
    side = 1 << m
    counts = {}
    instances = 0
    for coeff in product((0, 1), repeat=m*(m-1)//2):
        rows = alternating_matrix(m, iter(coeff))
        for b in range(1, side):
            instances += 1
            slices = [support(rows, b, polarity) for polarity in (0, 1)]
            for displacement in range(side**2):
                u, v = displacement % side, displacement // side
                for phase in range(side**2):
                    if not (displacement or phase):
                        continue
                    s, t = phase % side, phase // side
                    seen = any(pauli_numerator(labels, displacement, phase) for labels in slices)
                    predicted = (v == matrix_apply(rows, u) and not parity(b & u)
                                 and (s ^ matrix_apply(rows, t)) in (0, b))
                    assert seen == predicted
                    key = displacement, phase
                    counts[key] = counts.get(key, 0) + seen
    bound = Fraction(2, side) + Fraction(1, side-1)
    assert all(Fraction(count, instances) <= bound for count in counts.values())


def induction_checks():
    data = json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())
    out = data['linked_output']
    p = reference(data['source_gates'], data['source_output'])[0]
    assert p == Fraction(21, 64)
    for flip in (False, True):
        lifted = data['linked_gates'] + ([('X', out)] if flip else [])
        gates, flag = collective_swap(lifted, out, 3)
        analysis = Analysis(gates, flag)
        assert len(gates) == 200 + flip
        assert gates[-1] == ('H', flag)
        assert list(analysis.transitions(len(gates), analysis.out)) == []
        cert = decide(gates, flag)
        assert cert.label == 'UNRESOLVED' and (cert.lower, cert.upper) == (0, 1)
        print(f'{len(gates)} gates, true p={1-p if flip else p}, zero root reductions, default [0,1]')


if __name__ == '__main__':
    family_checks()
    induction_checks()
    print('Native circuits, exhaustive three-pair Pauli checks, and both stuck roots verified.')
