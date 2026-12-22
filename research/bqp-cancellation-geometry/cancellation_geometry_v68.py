"""Compile the output observable and sum each path variable at its last gate."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import decision_polynomial
from cancellation_geometry_v50 import Plan, bags, contract, verify_plan


@dataclass(frozen=True)
class TemporalResult:
    path_bits: int
    width: int
    entry_bound: int
    entries: int | None
    probability: Fraction | None


def solve(circuit,output=0,initial=0,*,max_width=18):
    """A width above the budget leaves a verified size forecast and no answer."""
    if max_width<0:
        raise ValueError('max_width must be nonnegative')
    order=[]
    poly,live,h=decision_polynomial(circuit,output,initial,retirement_order=order)
    scopes=bags(poly,live,order)
    width=max((scope.bit_count() for scope in scopes),default=0)
    limit=sum(1<<scope.bit_count() for scope in scopes)
    plan=Plan(0,tuple(order),width,limit)
    verify_plan(poly,live,plan,width)
    if width>max_width:
        return TemporalResult(len(order),width,limit,None,None)
    signed,_,entries=contract(poly,plan)
    assert h%2==0
    p=(1-Fraction(signed,1<<(h//2)))/2
    assert 0<=p<=1
    return TemporalResult(len(order),width,limit,entries,p)
