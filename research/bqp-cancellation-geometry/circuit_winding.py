"""Global sign certificates by slicing a cubic phase. Standard library only."""
from dataclasses import dataclass
from bqp_experiment_v5 import (bitlist, toggle, decision_polynomial, normalize,
                                coordinate_reduce, substitute)


@dataclass(frozen=True)
class Result:
    winding: int | None
    lower: int
    upper: int
    denominator: int
    pivots: int
    evaluated: int
    total: int


def pin(poly, mask, ones):
    """Fix the mask variables to the bits of ones, in the Boolean ring."""
    out=set()
    for m in poly:
        if not (m & mask & ~ones):
            toggle(out,m & ~mask)
    return frozenset(out)


def quadratic_gap(poly, variables):
    """Exact sum of signs by removing a paired product each time."""
    poly=set(poly)
    scale=1
    while True:
        xy=next((m for m in poly if m.bit_count()==2),0)
        if not xy:
            if any(poly):
                return 0
            return (-scale if 0 in poly else scale) << variables.bit_count()
        x,y=bitlist(xy)
        poly.remove(xy)
        A=[m^x for m in poly if m&x]
        B=[m^y for m in poly if m&y]
        poly={m for m in poly if not m&xy}
        for a in A:
            for b in B:
                toggle(poly,a|b)
        variables ^= xy
        scale <<= 1


def cover(poly):
    """All endpoints of a maximal disjoint family hit every cubic."""
    mask=0
    for m in sorted(poly):
        if m.bit_count()==3 and not mask&m:
            mask|=m
    # Remove redundant endpoints without compromising coverage.
    for bit in bitlist(mask):
        other=mask^bit
        if all(m.bit_count()!=3 or m&other for m in poly):
            mask=other
    return mask


def fixed_rank(poly,mask):
    """Rank of a principal block of the polar matrix fixed on all slices."""
    moving=mask
    for m in poly:
        if m.bit_count()==3 and (m&mask).bit_count()==1:
            moving|=m
    adj={}
    for m in poly:
        if m.bit_count()==2 and not m&moving:
            a,b=bitlist(m)
            adj[a]=adj.get(a,0)^b
            adj[b]=adj.get(b,0)^a
    piv={}
    for row in adj.values():
        while row:
            b=row & -row
            if b not in piv:
                piv[b]=row
                break
            row^=piv[b]
    assert len(piv)%2==0
    return len(piv)


def compile_phase(circuit,output):
    gates=normalize(circuit,output,0)
    ids={q:i for i,q in enumerate(sorted({output}|{q for g in gates for q in g[1:]}))}
    gs=[(op,*(ids[q] for q in qs)) for op,*qs in gates]
    poly,variables,h=decision_polynomial(gs,ids[output])
    assert h%2==0
    return poly,variables,1<<(h//2)


def reduce_step(poly,V):
    """Prefer a cheap single-axis affine derivative before a kernel search."""
    nonlinear=0
    for m in poly:
        if m.bit_count()==3:
            nonlinear|=m
    eligible=V & ~nonlinear
    if not eligible:
        return coordinate_reduce(poly,V)
    x=eligible & -eligible
    lin={m^x for m in poly if m&x}
    rest=frozenset(m for m in poly if not m&x)
    y=min(lin-{0},default=0)
    if not y:
        return (0 if 0 in lin else 2),rest,V^x
    return 2,substitute(rest,y,lin-{y}),V^x^y


def winding(circuit,output=0,*,budget=1024,reduce=True,axis_first=True):
    """A winding claim is conditional on the original promise. None means abstain."""
    if not isinstance(budget,int) or budget<0:
        raise ValueError('nonnegative integer budget required')
    poly,V,D=compile_phase(circuit,output)
    scale=1
    if reduce:
        while any(m.bit_count()==3 for m in poly):
            step=reduce_step(poly,V) if axis_first else coordinate_reduce(poly,V)
            if step is None:
                break
            factor,poly,V=step
            if not factor:
                return Result(None,0,0,D,0,0,0)
            scale*=factor
    mask=cover(poly)
    k=mask.bit_count()
    free=V^mask
    bound=abs(scale) << (free.bit_count()-fixed_rank(poly,mask)//2)
    total=1<<k
    subtotal=done=ones=0
    while True:
        radius=(total-done)*bound
        lo=max(-D,subtotal-radius)
        hi=min(D,subtotal+radius)
        assert lo<=hi
        no=3*hi>=D
        yes=3*lo<=-D
        if not (no and yes) or done>=budget or done==total:
            return Result(int(yes) if no!=yes else None,lo,hi,D,k,done,total)
        subtotal+=scale*quadratic_gap(pin(poly,mask,ones),free)
        done+=1
        ones=(ones-mask)&mask
