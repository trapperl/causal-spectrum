"""Native gates for cubic-phase return probabilities on a shared control and on a chain."""
from fractions import Fraction
from itertools import combinations

from bqp_experiment_v5 import normalize
from transported_charge import compact_gates


def phase_return(width, monomials, layers=1, flip=False):
    if width < 2 or layers < 1:
        raise ValueError('require at least two wires and one phase layer')
    h = [('H', i) for i in range(width)]
    gates = list(h)
    for _ in range(layers):
        for term in monomials:
            gate = {2: 'CX', 3: 'CCX'}[len(term)]
            gates.extend([('H', term[-1]), (gate, *term), ('H', term[-1])])
        gates.extend(h)
    gates.extend(('X', i) for i in range(width))
    out = 0
    for i in range(1, width):
        target = width+i-1
        gates.append(('CCX', out, i, target))
        out = target
    if flip:
        gates.append(('X', out))
    return gates, out


def coupled(m, edges, layers=2, flip=False):
    if m < 1:
        raise ValueError('positive number of sites required')
    terms = [(3*i, 3*i+1, 3*i+2) for i in range(m)]
    terms.extend((3*i, 3*j) for i, j in edges)
    return phase_return(3*m, terms, layers, flip)


def chain(m, layers=2, flip=False):
    return coupled(m, ((i-1, i) for i in range(1, m)), layers, flip)


def clique(m, layers=2, flip=False):
    return coupled(m, combinations(range(m), 2), layers, flip)


def graph_probability(m, layers, *, complete=False):
    """Independent contraction for the path graph or the complete graph."""
    if layers not in (1, 2):
        raise ValueError('reference supports one or two layers')
    weights = (4, 2) if layers == 1 else (4, 4, 4, -8)
    previous = {0: 1}
    for _ in range(m):
        following = {}
        for a, v in previous.items():
            for b, w in enumerate(weights):
                state = a ^ b if complete else b
                sign = (-1)**((a & b).bit_count() % 2)
                following[state] = following.get(state, 0)+v*w*sign
        previous = following
    numerator = sum(previous.values())
    return Fraction(numerator**2, 1 << ((layers+1)*3*m))


def shared_control(m, flip=False):
    terms = [(0, 2*i+1, 2*i+2) for i in range(m)]
    return phase_return(2*m+1, terms, flip=flip)


def common_parity(m, flip=False):
    return phase_return(3+m, [(0, 1, 2)]+[(0, 3+i) for i in range(m)], flip=flip)


def dephasing_reduction(circuit, output):
    """Return a promised circuit and the cut/wire whose off-diagonal mass is p/4."""
    source = normalize(circuit, output, 0)
    sites = sorted({output} | {q for gate in source for q in gate[1:]})
    gates = compact_gates(source, sites)
    flag = sites.index(output)
    c, b, both, out = range(len(sites), len(sites)+4)
    gates.append(('H', c))
    cut = len(gates)
    gates.extend([('H', flag), ('CX', c, flag), ('H', flag), ('H', c),
                  ('H', b), ('CCX', flag, b, both), ('CX', flag, out),
                  ('CX', both, out), ('CCX', both, c, out)])
    return gates, out, cut, c
