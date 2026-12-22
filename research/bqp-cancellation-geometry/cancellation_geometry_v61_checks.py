"""Exact support comparison, independent gate simulation and growing family checks."""
import json
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, parity, reference, substitute
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v18 import walsh
from cancellation_geometry_v24 import value
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v59_checks import gates
from cancellation_geometry_v60 import readout_branches
from cancellation_geometry_v60_checks import scramble
from cancellation_geometry_v59 import discover
from cancellation_geometry_v61 import solve, solve_phases, support_equations, parity_marginal


def emit(kind,**fields):
    print(json.dumps(dict(kind=kind,**fields),default=str),flush=True)


def random_checks():
    rng=Random(61001)
    routes,labels=Counter(),Counter()
    for n in range(1,8):
        terms=[sum(1<<i for i in group) for d in range(4)
               for group in combinations(range(n),d)]
        for trial in range(24):
            first,second=({m for m in terms if rng.random()<.25} for _ in range(2))
            shift=rng.randrange(1,1<<n)
            circuit,out=gates(n,first,second,[b.bit_length()-1 for b in bitlist(shift)],trial%2)
            p,branches=solve(circuit,out)
            assert p==reference(circuit,out)[0]
            labels['NO' if p<=Fraction(1,3) else 'YES' if p>=Fraction(2,3) else 'gap']+=1
            routes.update(b.method for b in branches)
            spectrum=walsh([(-1)**value(first,x) for x in range(1<<n)])
            occupied=[i for i,a in enumerate(spectrum) if a]
            baseline=[(mask,parity(mask & occupied[0])) for mask in range(1,1<<n)
                      if all(not parity(mask & (i^occupied[0])) for i in occupied)]
            assert tuple(affine_space(baseline,n)[2])==support_equations(first,n)
            forms=[rng.randrange(1<<n) for _ in range(3)]
            expected=[0]*8
            for i,a in enumerate(spectrum):
                index=sum(parity(mask & i)<<j for j,mask in enumerate(forms))
                expected[index]+=a*a
            assert parity_marginal(first,n,forms)==tuple(Fraction(v,1<<(2*n)) for v in expected)
    emit('random_checks',cases=sum(labels.values()),labels=labels,branch_methods=routes)


def old_boundary(m):
    q={(1<<(1+i))|(1<<(1+m+i)) for i in range(m)}
    g={1|t for t in q}
    return 2*m+1,g|{7<<(1+i) for i in range(0,m,3)},g,q


def nonlinear_boundary(m):
    f,g,swap=set(),set(),set()
    for j in range(m):
        x,y,b,c=(1<<(1+4*j+i) for i in range(4))
        f.update((b|x|y,c|x|y,c|x,1|b|x))
        swap.add(b|x)
        g.add(1|b|c)
    return 4*m+1,f,g,swap


def boundary_case(build,m,flip,change_basis=False):
    n,f,g,pair=build(m)
    if flip:
        f ^= pair
    if change_basis:
        f,g=scramble(n,f,g)
    weight,phases=readout_branches(f,g,n,1)
    old_dims=[discover(h,weight,n-1,0).d for h in phases]
    circ,out=gates(n,f,g,[0])
    p,branches=solve(circ,out,max_d=0)
    expected=Fraction((1<<m)+1,4<<m)
    assert p==(1-expected if flip else expected)
    if build==old_boundary:
        assert sorted(old_dims)==[0,m]
        assert sorted((b.method,b.quadratic_sums) for b in branches)==[
            ('constant on support',0),('path differences',1)]
    else:
        assert old_dims==[m,m]
        assert sorted(b.removed_pairs for b in branches)==[0,m]
        assert sum(b.quadratic_sums for b in branches)==3*m+1
    if n<=13:
        assert p==reference(circ,out)[0]
    emit(build.__name__,m=m,wires=n,flip=flip,scrambled=change_basis,
         old_dimensions=old_dims,probability=p,results=[asdict(b) for b in branches],
         statevector_checked=n<=13)


def masked_case(m,flip,shared_mask=False):
    n,f,g,swap=nonlinear_boundary(m)
    if flip:
        f ^= swap
    for j in range(m):
        x,_,b,c=(1<<(1+4*j+i) for i in range(4))
        if shared_mask:
            x=2  # first block's x coordinate on every pair
        f=substitute(f,x,{x,b,c})
        g=substitute(substitute(g,b,{b,x}),c,{c,x})
    weight,phases=readout_branches(f,g,n,1)
    selected=phases[int(flip)]
    assert not support_equations(selected,n-1)
    if m==2:
        for i,j in combinations(range(n-1),2):
            assert all(parity_marginal(selected,n-1,[1<<i,1<<j]))
    d=[discover(h,weight,n-1,0).d for h in phases]
    assert d==[m,m]
    circ,out=gates(n,f,g,[0])
    if shared_mask:
        expected=Fraction((1<<m)+1,4<<m)
        for j in range(m):
            b,c=1<<(4*j+2),1<<(4*j+3)  # compacted after removing z
            assert parity_marginal(selected,n-1,(b^1,c^1))[3]==0
        try:
            solve(circ,out,max_d=0)
        except Unsupported as error:
            assert f'd={m} exceeds cap' in str(error)
        else:
            raise AssertionError('expected the current discovery policy to miss the shared mask')
        if m==2:
            p,_=solve(circ,out)
            assert p==reference(circ,out)[0]==(1-expected if flip else expected)
        emit('shared_mask_limit',m=m,wires=n,flip=flip,old_dimensions=d,
             largest_dimension_needed=m,verified_hidden_pair_exclusions=m,
             exact_and_statevector_checked=m==2)
        return
    p,branches=solve(circ,out,max_d=0)
    expected=Fraction((1<<m)+1,4<<m)
    assert p==(1-expected if flip else expected)
    special=branches[int(flip)]
    assert special.removed_pairs==0 and special.reduced_components==m
    if n<=13:
        assert reference(circ,out)[0]==p
    emit('masked_pairs',m=m,wires=n,flip=flip,probability=p,old_dimensions=d,
         results=[asdict(b) for b in branches],statevector_checked=n<=13)


def nonlinear_pattern():
    # Four frequency bits obey h = e + b*c, invisible on every physical pair.
    x,y,t,b,c,e,h=[1<<i for i in range(7)]
    f={b|x,c|y,e|t,h|x|y,h|t}
    assert not support_equations(f,7)
    for i,j in combinations(range(7),2):
        assert all(parity_marginal(f,7,[1<<i,1<<j]))
    dist=parity_marginal(f,7,[b,c,e^h])
    assert tuple(i for i,p in enumerate(dist) if p)==(0,1,2,7)
    emit('nonlinear_pattern',affine_equations=0,full_physical_pairs=21,
         probabilities=dist)


if __name__=='__main__':
    random_checks()
    nonlinear_pattern()
    for m in (3,6,12,24,48):
        for flip in (False,True):
            boundary_case(old_boundary,m,flip)
    for flip in (False,True):
        boundary_case(old_boundary,6,flip,True)
    for m in (2,3,6,12,24,48):
        for flip in (False,True):
            boundary_case(nonlinear_boundary,m,flip)
    for m in (2,6,24):
        for flip in (False,True):
            masked_case(m,flip)
    for m in (2,6,24):
        masked_case(m,False,shared_mask=True)
