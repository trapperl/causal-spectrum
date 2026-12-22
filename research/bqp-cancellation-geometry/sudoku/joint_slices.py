"""Maximize the number of omitted groups after fixing a few shared parities."""
from itertools import combinations
from . import nonlinear
from .sudoku import bitlist,forms,insert


def planes(support):
    return sorted({pair for s in support for pair in combinations(bitlist(s),2)})


def optimum(m,support,controls):
    """Return the largest feasible omission mask by cardinality, breaking ties arbitrarily."""
    if (len(controls)>m or any(type(x)!=int or not 0<x<1<<m or x.bit_count()>2 for x in controls)
            or nonlinear.basis(controls)!=tuple(controls)
            or nonlinear.uncovered(planes(support),controls)):
        raise ValueError('invalid nonlinear controls')
    best = 0
    for values in range(1<<len(controls)):
        pins = {}
        for i,p in enumerate(controls):
            insert(pins,(p<<1)|(values>>i&1))
        first = forms(pins,m)
        if first is None:
            continue
        free = max(first).bit_length()-1
        eqs = {}
        for s in support:
            x = 1
            for bit in bitlist(s):
                x = nonlinear.affine_product(x,first[bit.bit_length()])
            insert(eqs,x)  # Each row needs at least one selected group.
        second = forms(eqs,free)
        if second is None:
            continue
        # Each coordinate is constant or a possibly complemented free bit.
        vote = {}
        mask = 0
        for i,p in enumerate(first[1:]):
            x = nonlinear.substitute(p,second)
            if x<2:
                mask |= x<<i
                continue
            if (x>>1).bit_count()!=1:
                raise ArithmeticError('expected a signed coordinate')
            vote.setdefault(x>>1,[0,0])[x&1] |= 1<<i
        for alternatives in vote.values():
            mask |= max(alternatives,key=int.bit_count)
        if any(s&mask==s for s in support):
            raise ArithmeticError('uncovered row')
        if mask.bit_count()>best.bit_count():
            best = mask
    return best


def solve(m,support,limit):
    controls = nonlinear.minimum(planes(support),limit)
    if controls is not None:
        return controls,optimum(m,support,controls)
