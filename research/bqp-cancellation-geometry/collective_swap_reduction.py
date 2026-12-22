"""Preserve arbitrary circuit acceptance in a collective swap on locally identical inputs."""
from bqp_experiment_v5 import normalize
from transported_charge import compact_gates


def collective_swap(circuit, output, pairs):
    if type(pairs) is not int or pairs < 1:
        raise ValueError('positive number of pairs required')
    source = normalize(circuit, output, 0)
    sites = sorted({output} | {q for gate in source for q in gate[1:]})
    gates = compact_gates(source, sites)
    source_bit = sites.index(output)
    left = range(len(sites), len(sites)+pairs)
    right = range(left.stop, left.stop+pairs)
    pads = range(right.stop, right.stop+pairs-1)
    flag = pads.stop
    for a, b in zip(left, right):
        gates.extend([('H', a), ('X', b), ('CX', a, b)])
    def phase(control, target):
        gates.extend([('H', target), ('CX', control, target), ('H', target)])
    for pad, a in zip(pads, left):
        gates.append(('H', pad))
        phase(pad, a)
        phase(pad, left[-1])
    phase(source_bit, left[-1])
    gates.append(('H', flag))
    for a, b in zip(left, right):
        gates.extend([('CX', a, b), ('CCX', flag, b, a), ('CX', a, b)])
    gates.append(('H', flag))
    return gates, flag
