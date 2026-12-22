"""Circuits used in the prefix discard certificates and the single-deletion reduction."""
from bqp_experiment_v5 import normalize
from transported_charge import compact_gates


def deletion_reduction(circuit, output):
    source = normalize(circuit, output, 0)
    sites = sorted({output} | {q for gate in source for q in gate[1:]})
    gates = compact_gates(source, sites)
    flag = sites.index(output)
    a, b, quarter, rest, measured = range(len(sites), len(sites)+5)
    gates.extend([('H', a), ('H', b), ('CCX', a, b, quarter),
                  ('X', rest), ('CX', quarter, rest),
                  ('CCX', flag, rest, measured), ('CCX', flag, quarter, measured)])
    return gates, measured  # The candidate deletion is the last gate.


def swap_pair(m, flip=False):
    """OR of two independent swap-test bits from maximally mixed m-bit registers."""
    if m < 1:
        raise ValueError('positive width required')
    gates = []
    for q in range(4*m):
        gates.extend([('H', q), ('CX', q, 4*m+q)])
    flags = (8*m, 8*m+1)
    for i, flag in enumerate(flags):
        gates.append(('H', flag))
        for j in range(m):
            a = 2*i*m+j
            b = a+m
            gates.extend([('CX', a, b), ('CCX', flag, b, a), ('CX', a, b)])
        gates.append(('H', flag))
    out = 8*m+2
    gates.extend([('CX', flags[0], out), ('CX', flags[1], out), ('CCX', *flags, out)])
    if flip:
        gates.append(('X', out))
    return gates, out


def rare_controls(count, flip=False):
    """Independent rare conjunctions, each toggling the measured bit."""
    if count < 1:
        raise ValueError('positive count required')
    k = (16*count-1).bit_length()
    out = count*(2*k-1)
    gates = [('X', out)] if flip else []
    controls = []
    for i in range(count):
        start = i*(2*k-1)
        gates.extend(('H', q) for q in range(start, start+k))
        previous = start
        for j in range(1, k):
            target = start+k+j-1
            gates.append(('CCX', previous, start+j, target))
            previous = target
        controls.append(previous)
    gates.extend(('CX', q, out) for q in controls)
    return gates, out
