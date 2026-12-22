"""Gate-only experiments for the common-mask family and coordinate changes."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, reference, substitute
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v59_checks import gates
from cancellation_geometry_v61_checks import nonlinear_boundary, emit
from cancellation_geometry_v61 import solve as previous_solve
from cancellation_geometry_v62 import reduce_polar_pairs, solve
from cancellation_geometry_v18 import walsh
from cancellation_geometry_v24 import value


def shared(m,flip,seed=None):
    n,f,g,swap=nonlinear_boundary(m)
    if flip:
        f ^= swap
    mask=2
    for j in range(m):
        b,c=1<<(3+4*j),1<<(4+4*j)
        f=substitute(f,mask,{mask,b,c})
        g=substitute(substitute(g,b,{b,mask}),c,{c,mask})
    if seed is not None:
        rng=Random(seed)
        for _ in range(3*(n-1)):
            i,j=rng.sample(range(1,n),2)
            a,b=1<<i,1<<j
            f=substitute(f,a,{a,b})
            g=substitute(g,b,{a,b})
    return gates(n,f,g,[0])


def expected(m,flip):
    p=Fraction((1<<m)+1,4<<m)
    return 1-p if flip else p


def family_checks():
    for m in (2,3,6,12,24,48):
        for flip in (False,True):
            circ,out=shared(m,flip)
            p,bs=solve(circ,out,max_d=0)
            assert p==expected(m,flip)
            assert bs[int(flip)].method=='polar pair certificates'
            assert bs[int(flip)].removed_pairs==m
            assert sum(b.quadratic_sums for b in bs)==3*m+1
            if m==2:
                assert p==reference(circ,out)[0]
            emit('common_mask',m=m,wires=4*m+1,flip=flip,p=p,
                 sums=sum(b.quadratic_sums for b in bs),certified_pairs=m)


def rotated_checks():
    for m in (2,4,6):
        routes=Counter()
        previous_success=0
        for seed in range(12):
            flip=bool(seed%2)
            circ,out=shared(m,flip,62000+seed)
            p=expected(m,flip)
            if m==2:
                assert p==reference(circ,out)[0]
            try:
                previous,_=previous_solve(circ,out,max_d=0)
            except Unsupported as e:
                assert 'exceeds cap' in str(e)
            else:
                assert previous==p
                previous_success+=1
            try:
                ans,bs=solve(circ,out,max_d=0)
            except Unsupported as e:
                assert 'exceeds cap' in str(e)
                routes['declined']+=1
                ans,bs=solve(circ,out)
            else:
                routes['solved']+=1
            assert ans==p
        emit('rotated',m=m,wires=4*m+1,seeds=12,cap_zero=routes,previous_cap_zero=previous_success,exact_with_fallback=12)


def controls():
    rng=Random(62019)
    counts=Counter()
    for n in range(2,9):
        terms=[sum(1<<i for i in group) for d in range(4)
               for group in combinations(range(n),d)]
        for trial in range(16):
            f,g=({m for m in terms if rng.random()<.3} for _ in range(2))
            shift=rng.randrange(1,1<<n)
            circ,out=gates(n,f,g,[b.bit_length()-1 for b in bitlist(shift)],trial%2)
            p,bs=solve(circ,out)
            assert p==reference(circ,out)[0]
            counts.update(b.method for b in bs)
    emit('random',cases=112,matched=112,branch_methods=counts)


def corner_checks():
    # The two frequency bits are xy and x(1+y). Linear phases translate
    # their spectrum and move the forbidden corner through all four choices.
    x,y,b,c=1,2,4,8
    weight={b|c}
    for offset in range(4):
        phase={b|x|y,c|x|y,c|x} ^ set(bitlist(offset<<2))
        spectrum=walsh([(-1)**value(phase,a) for a in range(16)])
        simpler,count=reduce_polar_pairs(phase,4,weight,{0:16})
        occupied=[w for w in range(16) if spectrum[w]]
        assert count==1 and all(t.bit_count()<2 for t in simpler)
        assert {w>>2 for w in occupied}==set(range(4))-{3^offset}
        assert all(value(weight,w)==value(simpler,w) for w in occupied)
    emit('forbidden_corner',translations=4,pointwise_checks=True)


if __name__=='__main__':
    corner_checks()
    family_checks()
    rotated_checks()
    controls()
