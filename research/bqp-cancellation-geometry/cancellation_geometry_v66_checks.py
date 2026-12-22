"""Archived failures, dense gate inputs, conditional signs and failure controls."""
from fractions import Fraction
from itertools import combinations
from math import comb
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v24 import value
from cancellation_geometry_v46 import random_chart
from cancellation_geometry_v51 import rewrite
from cancellation_geometry_v59_checks import gates
from cancellation_geometry_v61_checks import emit
from cancellation_geometry_v65 import certificate as previous_certificate
from cancellation_geometry_v65_checks import triangles,spectral_mean
from cancellation_geometry_v66 import bias_bound, certificate, eliminate, solve


def clique(m):
    f,h,n=triangles(m)
    h.update((1<<(5*i))|(1<<(5*j)) for i,j in combinations(range(m),2))
    return f,h,n


def archived():
    for m in (2,4,6,8,12):
        f,h,n=clique(m)
        for seed in ([None,66001,66002,66003,66004] if m in (4,6,8) else [None]):
            ff,hh=f,h
            if seed is not None:
                a,b=random_chart(n,Random(seed))
                ff,hh=rewrite(f,a),rewrite(h,b)
            ans=certificate(ff,hh,n)
            assert ans.expectation==Fraction(3,4)**m and ans.eliminated==m
            assert ans.local_assignments==32*m and ans.table_entries==0
            assert all(sorted(map(abs,t))==[0,12] for t in ans.first_tables)
            if m==2:
                assert ans.expectation==spectral_mean(ff,hh,n)
            old=None
            if seed is None and m in (4,6,8):
                old=previous_certificate(ff,hh,n) is not None
                assert not old
            emit('complete_graph',m=m,seed=seed,bias=ans.expectation,
                 pinned=ans.eliminated,local_assignments=ans.local_assignments,
                 residual_table_entries=ans.table_entries,previous_certificate=old)


def gate_cases():
    for m in (2,4,6):
        f,h,n=clique(m)
        for seed in (None,66100+m):
            # Selector z shifts both A and B in block one. The measured wire
            # and gates are the only information passed to the solver.
            ff={t<<1 for t in f}^{3,5}
            gg={1|(t<<1) for t in h}
            if seed is not None:
                a,b=random_chart(n,Random(seed))
                ff=rewrite(ff,[1]+[r<<1 for r in a])
                gg=rewrite(gg,[1]+[r<<1 for r in b])
            for flip in (False,True):
                circuit,out=gates(n+1,ff,gg,[0],flip)
                p,branches=solve(circuit,out,0)
                truth=Fraction(1,2)-Fraction(1,4)*Fraction(3,4)**(m-1)
                assert p==(1-truth if flip else truth)
                assert all(b.method=='signed block boundaries' for b in branches)
                if m==2:
                    assert p==reference(circuit,out)[0]
                emit('gate',wires=n+1,seed=seed,flip=flip,p=p,
                     local_assignments=[b.local_assignments for b in branches],
                     eliminated=[b.eliminated for b in branches])


def controls():
    # The local signs now depend on B even at A=0. Every boundary retains
    # two nonzero weights. Local A=0 has weight 1/2 and A=1 has weight 1/4.
    for m in (2,4,6):
        f,h,n=clique(m)
        h.update(2<<(5*i) for i in range(m))
        truth=sum(comb(m,j)*Fraction(1,2)**(m-j)*Fraction(1,4)**j*
                  (-1)**(j*(j-1)//2) for j in range(m+1))
        for seed in (None,66111):
            ff,hh=f,h
            if seed is not None:
                rows,dual=random_chart(n,Random(seed))
                ff,hh=rewrite(f,rows),rewrite(h,dual)
            ans=certificate(ff,hh,n)
            assert ans.expectation==truth and ans.modulo_four_blocks==m
            assert ans.eliminated==0
        if m==2:
            assert spectral_mean(f,h,n)==truth
        emit('all_boundaries_live',m=m,analytic_bias=truth,modulo_four_blocks=m,charts_checked=2)

    f,h,n=clique(6)
    h.update(2<<(5*i) for i in range(6))
    h.remove(1|(1<<5))
    assert certificate(f,h,n) is None
    caps=[bias_bound(f,h,n),bias_bound(f^{1,2},h,n)]
    assert caps==[Fraction(3,4)**6]*2
    radius=sum(caps)/4
    assert radius<Fraction(1,6)
    emit('incomplete_graph',m=6,missing_edges=1,new_certificate=False,
         branch_bounds=caps,gate_interval=[Fraction(1,2)-radius,Fraction(1,2)+radius])
    # Test the same absolute bound for arbitrary A-only graph edges and
    # independent linear shifts of the A and B frequencies.
    rng=Random(66093)
    for m in (4,6):
        f,h,n=triangles(m)
        # A fixed path keeps every block attached and its boundary visible.
        h.update((1<<(5*i))|(1<<(5*j)) for i,j in combinations(range(m),2)
                 if j==i+1 or rng.randrange(2))
        for _ in range(4):
            shifted=f^{1<<(5*i+j) for i in range(m) for j in (0,1) if rng.randrange(2)}
            assert bias_bound(shifted,h,n)<=Fraction(3,4)**m
    emit('arbitrary_graph_bound',tested_shifts=8,promise_excluded_from_m=4)

    # One nonlinear internal term per block plus arbitrary local/constant
    # terms and cross-edge signs. Explicit enumeration verifies every match.
    rng=Random(66073)
    hits=zero=negative=declines=0
    masks=[7,56,448]
    eligible=[t for t in range(512) if t.bit_count()<=2 or t in masks]
    for _ in range(160):
        poly={t for t in eligible if rng.random()<.12}
        ans=eliminate(poly,masks,9)
        if ans is None:
            declines+=1
        else:
            truth=Fraction(sum(1-2*value(poly,x) for x in range(512)),512)
            assert ans[0]==truth
            hits+=1
            zero+=truth==0
            negative+=truth<0
    assert hits and declines and zero and negative
    emit('random_signed_tables',certified=hits,declined=declines,zero=zero,negative=negative)


if __name__=='__main__':
    controls()
    archived()
    gate_cases()
