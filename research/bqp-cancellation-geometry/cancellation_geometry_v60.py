"""R60: split the *input* by the output's readout parity before R59 discovery."""
from dataclasses import dataclass
from fractions import Fraction

from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import compact
from cancellation_geometry_v22 import hyperplane
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v59 import signed_overlap


@dataclass(frozen=True)
class Result:
    probability: Fraction
    branch_dimensions: tuple
    quadratic_sums: int


def readout_branches(first,second,n,shift):
    """Fold the two opposite Fourier indices into two input hyperplanes."""
    live=(1<<n)-1
    pivot=shift & -shift
    # The two Fourier indices differ by shift. At their unique representative
    # with zero pivot the other frequency coordinates have their original labels.
    weight=compact({m for m in derivative(second,shift) if not m & pivot},live^pivot)
    return weight,[compact(f,w) for f,w in hyperplane(first,live,shift)]


def solve_phases(first,second,n,shift,offset=False,max_d=None):
    if n<1 or not 0<=shift<1<<n:
        raise ValueError('invalid width or shift')
    if any(m<0 or m.bit_length()>n or m.bit_count()>3 for f in (first,second) for m in f):
        raise Unsupported('requires cubic-or-lower phases on the data wires')
    if not shift:
        return Result(Fraction(int(offset)),(),0)
    weight,phases=readout_branches(first,second,n,shift)
    branches=[signed_overlap(phase,weight,n-1,0,max_d) for phase in phases]
    expectation=(branches[0][0]-branches[1][0])/2
    probability=(1 + (expectation if offset else -expectation))/2
    assert 0<=probability<=1
    return Result(probability,tuple(d for _,d,_ in branches),sum(k for _,_,k in branches))


def solve(circuit,output,max_d=None):
    for data,prefix,mark1,middle,mark2,shift,offset in phase_blocks(circuit,output):
        n=len(data)
        mask=sum(1<<i for i,w in enumerate(data) if w in shift)
        try:
            f=predicate(data,prefix[n:],mark1)
            g=predicate(data,middle,mark2)
        except Unsupported:
            continue
        return solve_phases(f,g,n,mask,offset,max_d)
    raise Unsupported('requires a verified two-phase layout and recoverable predicates')
