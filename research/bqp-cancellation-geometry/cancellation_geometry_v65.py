"""Compute a Fourier-weighted expectation as one cubic sign sum."""
from dataclasses import dataclass
from fractions import Fraction

from cancellation_geometry_v17 import compact
from cancellation_geometry_v50 import core
from cancellation_geometry_v51 import center_blocks, rewrite
from cancellation_geometry_v61 import Branch, solve as gate_solve
from cancellation_geometry_v64 import branch as previous_branch, exact_bias


def doubled_phase(f,h,n):
    """ANF for F(x)+F(y)+H(w)+(x+y)·w over three binary registers."""
    poly=set(f) ^ {t<<n for t in f} ^ {t<<(2*n) for t in h}
    for i in range(n):
        w=1<<(2*n+i)
        poly.update((w|1<<i,w|1<<(n+i)))
    return poly


@dataclass(frozen=True)
class Result(Branch):
    residual_bits: int = 0
    block_sizes: tuple = ()
    table_entries: int = 0


def certificate(f,h,n):
    poly=doubled_phase(f,h,n)
    residual,active,scale=core(poly,(1<<(3*n))-1)
    k=active.bit_count()
    if not scale:
        return Result(Fraction(0),0,'zero cubic sum',0)
    poly=compact(residual,active)
    answer=exact_bias(poly,k)
    sizes=()
    if answer is None:
        # core has exhausted the cubic radical. Central idempotents give
        # invariant summands of the remaining trilinear form.
        blocks,_=center_blocks(poly,k)
        if len(blocks)==1:
            return None
        sizes=tuple(map(len,blocks))
        transformed=rewrite(poly,[v for block in blocks for v in block])
        answer=exact_bias(transformed,k)
        if answer is None:
            return None
    bias,sums,entries=answer
    # exact_bias averages over k remaining bits; the original sum is
    # normalized by 2^(2n), the square of the Walsh normalization.
    avg=bias*Fraction(scale<<k,1<<(2*n))
    assert -1<=avg<=1
    return Result(avg,0,'doubled phase',sums,residual_bits=k,
                  block_sizes=sizes,table_entries=entries)


def branch(f,h,n,max_d=None,parity_reducer=None):
    ans=certificate(f,h,n)
    return ans if ans is not None else previous_branch(f,h,n,max_d)


def solve(circuit,output,max_d=None):
    return gate_solve(circuit,output,max_d,branch_solver=branch)
