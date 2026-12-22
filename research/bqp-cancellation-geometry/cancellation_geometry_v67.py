"""Run deterministic cancellation certificates directly on a universal gate list."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import decision_polynomial
from cancellation_geometry_v17 import compact
from cancellation_geometry_v50 import core
from cancellation_geometry_v51 import center_blocks, rewrite
from cancellation_geometry_v64 import exact_bias
from cancellation_geometry_v66 import eliminate


@dataclass(frozen=True)
class Audit:
    path_bits: int
    hadamards: int
    residual_bits: int
    bias_multiplier: Fraction
    blocks: tuple
    method: str
    probability: Fraction | None


def audit(circuit,output=0,initial=0):
    """None for probability means this polynomial-time certificate declined."""
    poly,live,h=decision_polynomial(circuit,output,initial)
    assert h%2==0
    residual,active,scale=core(poly,live)
    k=active.bit_count()
    multiplier=Fraction(scale<<k,1<<(h//2))
    sizes=()

    def result(method,bias):
        probability=None if bias is None else (1-multiplier*bias)/2
        assert probability is None or 0<=probability<=1
        return Audit(live.bit_count(),h,k,multiplier,sizes,method,probability)

    if not scale:
        return result('zero signed sum',Fraction(0))
    residual=compact(residual,active)
    direct=exact_bias(residual,k)
    if direct is not None:
        return result('quadratic or bounded width',direct[0])
    parts,_=center_blocks(residual,k)
    sizes=tuple(map(len,parts))
    if len(parts)>1:
        residual=rewrite(residual,[v for part in parts for v in part])
        direct=exact_bias(residual,k)
        if direct is not None:
            return result('bounded width after decomposition',direct[0])
        masks=[]
        start=0
        for size in sizes:
            masks.append(((1<<size)-1)<<start)
            start+=size
        answer=eliminate(residual,masks,k)
        if answer is not None:
            return result('signed block boundaries',answer[0])
    return result('unresolved',None)


def decide(circuit,output=0,initial=0,*,max_nodes=5000):
    """Return (label, probability interval, structural audit, branch nodes).

    YES and NO use the stated 1/3 versus 2/3 promise. GAP proves that the
    promise fails; UNRESOLVED leaves both labels possible.
    """
    from bqp_experiment_v5 import BudgetExceeded, gap_certificate
    gates=list(circuit)
    info=audit(gates,output,initial)
    nodes=0
    if info.probability is None:
        try:
            (lo,hi),stats=gap_certificate(gates,output,initial,max_nodes=max_nodes)
            nodes=stats.work
        except BudgetExceeded:
            lo,hi=Fraction(0),Fraction(1)
    else:
        lo=hi=info.probability
    yes_possible=hi>=Fraction(2,3)
    no_possible=lo<=Fraction(1,3)
    if yes_possible and no_possible:
        label='UNRESOLVED'
    elif yes_possible:
        label='YES'
    elif no_possible:
        label='NO'
    else:
        label='GAP'
    return label,(lo,hi),info,nodes
