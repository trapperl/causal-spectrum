"""Archived triangle, dense changes of basis, promised circuits and controls."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v18 import walsh
from cancellation_geometry_v24 import value
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v46 import random_chart
from cancellation_geometry_v51 import rewrite, center_blocks
from cancellation_geometry_v59_checks import gates
from cancellation_geometry_v61_checks import emit
from cancellation_geometry_v64 import branch as old_branch, charts, projection
from cancellation_geometry_v65 import branch, certificate, solve, doubled_phase
from cancellation_geometry_v50 import core
from cancellation_geometry_v17 import compact


def triangles(m,promised=False):
    f,h=set(),set()
    for i in range(m):
        a,b,c,d,t=[1<<(5*i+j) for j in range(5)]
        f.update((a|b|t,a|c|t,b|c|t))
        h.update((a|b,c|d))
        if promised:
            h.add(a|c)
    return f,h,5*m


def spectral_mean(f,h,n):
    spectrum=walsh([(-1)**value(f,x) for x in range(1<<n)])
    return Fraction(sum(a*a*(-1)**value(h,w) for w,a in enumerate(spectrum)),1<<(2*n))


def old_route(f,h,n):
    try:
        return old_branch(f,h,n,0).method
    except Unsupported as exc:
        assert 'exceeds cap' in str(exc)
        return 'declined'


def original():
    f,h,n=triangles(1)
    p,v,_=core(doubled_phase(f,h,n),(1<<(3*n))-1)
    blocks,dim=center_blocks(compact(p,v),v.bit_count())
    assert list(map(len,blocks))==[5] and dim==1
    emit('single_block',reduced_dimension=5,cubic_center_dimension=dim)
    for m in (1,2,6,12,24):
        f,h,n=triangles(m)
        p=certificate(f,h,n)
        assert p.expectation==Fraction(3,4)**m
        assert p.table_entries==46*m
        if m<=2:
            assert p.expectation==spectral_mean(f,h,n)
        if m==6:
            assert charts(projection(f,h,n)) is None
            assert old_route(f,h,n)=='declined'
        emit('archived_family',m=m,branch_wires=n,bias=p.expectation,
             entries=p.table_entries,reduced_bits=p.residual_bits)
    for m in (2,4,6):
        f,h,n=triangles(m)
        for seed in range(65010,65014):
            rows,dual=random_chart(n,Random(seed))
            ff,hh=rewrite(f,rows),rewrite(h,dual)
            p=certificate(ff,hh,n)
            assert p.expectation==Fraction(3,4)**m
            assert sorted(p.block_sizes)==[5]*m or not p.block_sizes
            if m==2:
                assert p.expectation==spectral_mean(ff,hh,n)
            emit('dense_archived',m=m,seed=seed,bias=p.expectation,entries=p.table_entries,
                 center_sizes=p.block_sizes,previous=old_route(ff,hh,n) if m==6 else None)


def promised_cases():
    for m,seeds in ((1,[None,65101]),(2,[None,65102]),(6,[None,65103,65104]),(24,[None])):
        f,h,n=triangles(m,True)
        for seed in seeds:
            # z chooses between the original phase and a shift of a,b in block one.
            ff={t<<1 for t in f}^{3,5}
            gg={1|(t<<1) for t in h}
            if seed is not None:
                rows,dual=random_chart(n,Random(seed))
                ff=rewrite(ff,[1]+[r<<1 for r in rows])
                gg=rewrite(gg,[1]+[r<<1 for r in dual])
            for flip in (False,True):
                circ,out=gates(n+1,ff,gg,[0],flip)
                p,bs=solve(circ,out,0)
                assert p==Fraction(3 if flip else 1,4)
                assert [b.expectation for b in bs]==[1,0]
                assert all(b.method in ('doubled phase','zero cubic sum') for b in bs)
                if m<=2:
                    assert reference(circ,out)[0]==p
                emit('promised',m=m,wires=n+1,seed=seed,flip=flip,p=p,
                     methods=[b.method for b in bs],sums=sum(b.quadratic_sums for b in bs),
                     entries=sum(b.table_entries for b in bs))


def controls():
    f,h={7},{3,4}
    assert projection(f,h,3) is None
    assert certificate(f,h,3).expectation==spectral_mean(f,h,3)==Fraction(1,2)
    rng=Random(65202)
    accepted=declined=0
    methods=Counter()
    for n in range(1,9):
        terms=[sum(1<<i for i in s) for d in range(4) for s in combinations(range(n),d)]
        for i in range(16):
            f,g=({t for t in terms if rng.random()<.30} for _ in range(2))
            h={t for t in g if t.bit_count()<=2}
            truth=spectral_mean(f,h,n)
            cert=certificate(f,h,n)
            if cert is None:
                declined+=1
                assert branch(f,h,n).expectation==truth
            else:
                accepted+=1
                assert cert.expectation==truth
            shift=rng.randrange(1,1<<n)
            circ,out=gates(n,f,g,[b.bit_length()-1 for b in bitlist(shift)],i%2)
            p,bs=solve(circ,out)
            assert p==reference(circ,out)[0]
            methods.update(b.method for b in bs)
    emit('controls',random_branch_certified=accepted,random_branch_declined=declined,
         random_gate_matches=128,branch_methods=methods,fully_measured_cubic_bias='1/2')


def connected_readouts():
    for m in (4,6,8):
        f,h,n=triangles(m)
        for clique in (False,True):
            links={(1<<(5*i))|(1<<(5*j)) for i,j in combinations(range(m),2)
                   if clique or j==i+1}
            ans=certificate(f,h^links,n)
            expected=Fraction(3,4)**m
            if clique:
                assert ans is None
            else:
                assert ans.expectation==expected
            emit('coupled_readout',m=m,links='clique' if clique else 'path',
                 new_certificate=ans is not None,analytic_bias=expected,
                 entries=ans.table_entries if ans is not None else None)


if __name__=='__main__':
    connected_readouts()
    original()
    promised_cases()
    controls()
