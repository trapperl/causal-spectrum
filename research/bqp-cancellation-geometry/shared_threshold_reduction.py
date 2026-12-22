"""Promise-preserving reduction from arbitrary project circuits to three-bit comparisons."""
from bqp_experiment_v5 import normalize
from late_readout_families import append_comparison


def comparison_reduction(circuit, output):
    source = normalize(circuit, output, 0)
    sites = sorted({output} | {q for gate in source for q in gate[1:]})
    threshold = range(3)
    gates = [('H', q) for q in threshold]
    next_wire = 3
    flags = []
    for _ in range(3):
        mapping = {q: next_wire+i for i, q in enumerate(sites)}
        gates.extend((name, *(mapping[q] for q in qs)) for name, *qs in source)
        flags.append(mapping[output])
        next_wire += len(sites)
    majority = next_wire
    a, b, c = flags
    gates.extend([('CCX', a, b, majority), ('CCX', a, c, majority), ('CCX', b, c, majority)])
    key = range(majority+1, majority+4)
    for q in key[:2]:
        gates.extend([('X', q), ('CX', majority, q)])
    first, next_wire = append_comparison(gates, threshold, key, key.stop)
    gates.extend(('X', q) for q in key)
    second, _ = append_comparison(gates, threshold, key, next_wire)
    gates.append(('CX', second, first))
    return gates, first
