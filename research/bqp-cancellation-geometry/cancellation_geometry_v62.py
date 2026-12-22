"""Choose parity pairs from the polar matrix of the recovered quadratic readout."""
from bqp_experiment_v5 import bitlist, toggle
from cancellation_geometry_v61 import _marginal, solve as support_solve


def reduce_polar_pairs(phase,n,weight,moments):
    """Remove a rank-two contribution only after certifying a missing corner."""
    out=set(weight)
    removed=0
    while True:
        rows={}
        edges=[]
        for term in out:
            if term.bit_count()==2:
                i,j=bitlist(term)
                rows[i]=rows.get(i,0)^j
                rows[j]=rows.get(j,0)^i
                edges.append((i,j))
        # Small parities first. This order affects discovery, never validity.
        edges.sort(key=lambda ij:(sum(rows[i].bit_count() for i in ij),ij))
        for i,j in edges:
            u,v=rows[i],rows[j]
            probs=_marginal(phase,n,(u,v),moments)
            if 0 not in probs:
                continue
            corner=probs.index(0)
            # XOR the indicator of the impossible corner into the readout.
            for a in bitlist(u):
                for b in bitlist(v):
                    toggle(out,a|b)
            if not corner & 2:
                out.symmetric_difference_update(bitlist(u))
            if not corner & 1:
                out.symmetric_difference_update(bitlist(v))
            if corner==0:
                toggle(out,0)
            removed+=1
            break
        else:
            return frozenset(out),removed


def solve(circuit,output,max_d=None):
    return support_solve(circuit,output,max_d,parity_reducer=reduce_polar_pairs)
