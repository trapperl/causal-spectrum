"""Lift any promised gate circuit to an abstention of the frozen sector/charge solver."""
from bqp_experiment_v5 import cone, normalize


def prepare_cell(offset, *, last=False):
    """Prepare a uniform eight-string support on a,b,c,d in little-endian order."""
    a,b,c,d = range(offset,offset+4)
    gates = [('H',a),('H',b),('H',c),('CCX',a,b,d),('CX',d,a),('CCX',c,d,a)]
    if last:
        gates.append(('CX',a,c))
    return gates


def lift(circuit, output=0, initial=0, *, cells=5, phase_links=False):
    """Return (gate list, output) for an all-zero input. Five cells exceed the frozen 384-term budget."""
    if cells<1:
        raise ValueError("a positive cell count is required")
    source = cone(normalize(circuit,output,initial),output)
    sites = sorted({output,*(q for gate in source for q in gate[1:])})
    position = {q:i for i,q in enumerate(sites)}
    starts = [len(sites)+4*j for j in range(cells+1)]
    a,b,c,d = range(starts[-1],starts[-1]+4)
    target = d+1
    gates = []
    for start in starts:
        gates.extend(prepare_cell(start,last=(start==starts[-1])))
    gates.extend(('X',position[q]) for q in sites if (initial>>q)&1)
    gates.extend((name,*(position[q] for q in qs)) for name,*qs in source)
    if phase_links:
        # Controlled phases keep the classical tail probabilities unchanged.
        for start in starts:
            q = start+2
            gates.extend([('H',q),('CX',position[output],q),('H',q)])
    gates.extend(('CCX',start,start+1,position[output]) for start in starts)
    gates.append(('CX',position[output],target))
    gates.extend(('CCX',start+2,start+3,target) for start in starts[:-1])
    gates.extend([('CCX',a,b,c),('CCX',c,d,target)])
    return gates,target
