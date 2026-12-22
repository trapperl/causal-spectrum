"""Bounded deterministic decision on a universal circuit. Input JSON on stdin."""
import json
import sys
from dataclasses import asdict

from bqp_experiment_v5 import BudgetExceeded, gap_certificate, quotient
from cancellation_geometry_v67 import audit
from cancellation_geometry_v68 import solve as temporal
from cancellation_geometry_v69 import Certificate, solve as symbolic


def decide(circuit,output=0,initial=0):
    """YES/NO assume the BQP promise. GAP and UNRESOLVED are distinct outcomes."""
    circuit=list(circuit)
    ans=symbolic(circuit,output,initial)
    if ans.label!='UNRESOLVED':
        return ans
    ordered=temporal(circuit,output,initial,max_width=10)
    if ordered.probability is not None:
        return Certificate('temporal width <=10',ordered.probability,ordered.probability)
    try:
        (lo,hi),_=quotient(circuit,output,initial,max_terms=2048,interval=True)
        ans=Certificate('Pauli quotient',lo,hi)
        if ans.label!='UNRESOLVED':
            return ans
    except BudgetExceeded:
        pass
    try:
        (lo,hi),_=gap_certificate(circuit,output,initial,max_nodes=1500,fill_cap=16)
        ans=Certificate('signed search',max(lo,ans.lower),min(hi,ans.upper))
        if ans.label!='UNRESOLVED':
            return ans
    except BudgetExceeded:
        pass
    structural=audit(circuit,output,initial)
    if structural.probability is not None:
        p=structural.probability
        return Certificate(structural.method,p,p)
    return Certificate('unresolved',ans.lower,ans.upper)


if __name__=='__main__':
    problem=json.load(sys.stdin)
    result=decide(problem['gates'],problem.get('output',0),problem.get('initial',0))
    print(json.dumps(dict(label=result.label,**asdict(result)),default=str))
