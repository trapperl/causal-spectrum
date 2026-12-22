"""Promise-preserving coherent inputs for the shared-message and residual table routes."""
from itertools import combinations

from bqp_experiment_v5 import normalize
from transported_charge import compact_gates


def lift(circuit, output, vertices, *, quadratic_readout=False):
    """Encode each vertex pair product in a tag or in the parities of two triples."""
    if type(vertices) is not int or vertices < 2:
        raise ValueError('at least two vertices required')
    gates = normalize(circuit, output, 0)
    sites = sorted({output} | {q for gate in gates for q in gate[1:]})
    result = compact_gates(gates, sites)
    measured = sites.index(output)
    first = len(sites)
    data = range(first, first+vertices)
    pairs = list(combinations(data, 2))
    stride = 6 if quadratic_readout else 1
    tags = range(data.stop, data.stop+stride*len(pairs))
    result.extend(('H', q) for q in data)
    result.extend(('H', t) for t in tags)
    for index,(i,j) in enumerate(pairs):
        first_tag = tags.start + stride*index
        starts = (first_tag, first_tag+3) if quadratic_readout else (first_tag,)
        for t in starts:
            result.extend([('H',j), ('CCX',t,i,j), ('H',j)])
            if quadratic_readout:
                # Triangle phase and a linear offset. The decoded triple's parity is ij.
                result.extend([('H',t), ('X',t), ('H',t)])
                for u,v in combinations(range(t,t+3),2):
                    result.extend([('H',v), ('CX',u,v), ('H',v)])
    result.extend(('H',t) for t in tags)
    if quadratic_readout:
        for t in range(tags.start,tags.stop,6):
            for u in range(t,t+3):
                for v in range(t+3,t+6):
                    result.append(('CCX',u,v,measured))
    else:
        result.extend(('CX',t,measured) for t in tags)
    result.extend(('CCX',i,j,measured) for i,j in pairs)
    return result, measured
