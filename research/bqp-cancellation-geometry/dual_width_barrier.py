"""Probability-preserving test family for forward frames and backward stabilizer leaves."""
from bqp_experiment_v5 import cone, normalize
from transported_charge import compact_gates


def lift(source, output=0, initial=0, *, pairs=8, phase_links=False):
    """Return a zero-input circuit, its output and the two proved barrier cuts."""
    if type(pairs) is not int or pairs < 1:
        raise ValueError('positive pair count required')
    gates = cone(normalize(source,output,initial),output)
    sites = sorted({output, *(q for gate in gates for q in gate[1:])})
    out = sites.index(output)
    result = [('X',i) for i,q in enumerate(sites) if (initial >> q) & 1]
    result.extend(compact_gates(gates,sites))
    base = len(sites)
    for i in range(pairs):
        a = base+3*i
        result.extend([('H',a),('H',a+1),('CCX',a,a+1,a+2)])
    prepared = len(result)
    if phase_links:
        for i in range(pairs):
            t = base+3*i+2
            neighbour = base+3*((i+1) % pairs)
            result.extend([('H',neighbour),('CX',t,neighbour),('H',neighbour)])
    result.extend(('CX',base+3*i+2,out) for i in range(pairs))
    # Each paired shear preserves the binary inner product of the two registers.
    for i in range(pairs-1):
        a = base+3*i
        result.extend([('CX',a,a+3),('CX',a+4,a+1)])
    measured = len(result)
    result.extend(('CCX',base+3*i,base+3*i+1,out) for i in range(pairs))
    return result,out,prepared,measured
