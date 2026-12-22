"""Promised fair-seed circuits whose large affine restrictions all retain both outputs."""
from fractions import Fraction

from bqp_experiment_v5 import normalize


def acceptance(p):
    return Fraction(1, 8) + Fraction(3, 4)*(3*p*p-2*p*p*p)


def lift(circuit, output, pairs):
    """Encode three independent trials and three override bits. Return gates, output."""
    if type(pairs) is not int or pairs < 1:
        raise ValueError('positive width required')
    gates = normalize(circuit, output, 0)
    inputs = []
    for gate in gates:
        if gate[0] != 'H':
            break
        inputs.append(gate[1])
    classical = gates[len(inputs):]
    if len(set(inputs)) != len(inputs) or any(g[0] == 'H' for g in classical):
        raise ValueError('expected distinct initial fair seeds followed by classical gates')
    sites = sorted({output} | {q for g in gates for q in g[1:]})
    r = 3*len(inputs)+3
    stride = 2*pairs+1
    n = r*stride
    result = [('H', i) for i in range(n)]
    interface = list(range(n, n+r))
    for j, target in enumerate(interface):
        first = stride*j
        result.append(('CX', first, target))
        for i in range(pairs):
            a = first+1+2*i
            result.append(('CCX', a, a+1, target))
    next_wire = n+r
    answers = []
    for j in range(3):
        wires = dict(zip(inputs, interface[j*len(inputs):(j+1)*len(inputs)]))
        for q in sites:
            if q not in wires:
                wires[q] = next_wire
                next_wire += 1
        result.extend((g[0], *(wires[q] for q in g[1:])) for g in classical)
        answers.append(wires[output])
    a, b, c = answers
    majority = next_wire
    result.extend(('CCX', i, j, majority) for i, j in ((a, b), (b, c), (a, c)))
    i, j, k = interface[-3:]
    both, all_one, neither, all_zero, out = range(next_wire+1, next_wire+6)
    result += [('CCX', i, j, both), ('CCX', both, k, all_one),
               ('X', i), ('X', j), ('X', k),
               ('CCX', i, j, neither), ('CCX', neither, k, all_zero),
               ('CX', majority, out), ('CX', all_zero, out),
               ('CCX', majority, all_one, out), ('CCX', majority, all_zero, out)]
    return result, out
