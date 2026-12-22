"""Recover planes on the fixed R62 ledger and on fresh dense coordinate charts."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v18 import walsh
from cancellation_geometry_v24 import value
from cancellation_geometry_v46 import random_chart
from cancellation_geometry_v51 import rewrite
from cancellation_geometry_v59_checks import gates
from cancellation_geometry_v61 import parity_marginal, solve as gate_solve
from cancellation_geometry_v61_checks import emit, nonlinear_boundary
from cancellation_geometry_v62_checks import shared, expected
from cancellation_geometry_v63 import branch, parity_planes, projection, solve


def measured(circ,out,m,flip):
    discoveries=[]
    def inspect(f,h,n,cap,reducer):
        decision=branch(f,h,n,cap)
        if decision.method=='constant derivative readout':
            planes=parity_planes(f,h,n)
            assert len(planes)==m
            for plane in planes:
                probs=parity_marginal(f,n,plane)
                assert probs.count(0)==1
            discoveries.append(len(planes))
        return decision
    p,bs=gate_solve(circ,out,0,branch_solver=inspect)
    assert discoveries==[m] and p==expected(m,flip)
    assert sorted(b.quadratic_sums for b in bs)==[0,1]
    return p


def dense(m,seed,flip):
    n,f,g,swap=nonlinear_boundary(m)
    if flip:
        f^=swap
    # A uniform invertible chart already hides both the pairs and any common
    # mask: composing with a fixed shared-mask shear preserves uniformity.
    rows,dual=random_chart(n-1,Random(seed))
    f=rewrite(f,[1]+[r<<1 for r in rows])
    g=rewrite(g,[1]+[r<<1 for r in dual])
    return gates(n,f,g,[0])


def rewrites():
    for m in (2,4,6):
        for kind,seeds in [('archived',range(62000,62012)),('fresh_dense',range(63000,63006))]:
            for seed in seeds:
                flip=bool(seed%2)
                circ,out=shared(m,flip,seed) if kind=='archived' else dense(m,seed,flip)
                p=measured(circ,out,m,flip)
                if m==2:
                    assert p==reference(circ,out)[0]
            emit(kind,m=m,wires=4*m+1,cases=len(seeds),exact=len(seeds),
                 planes_checked_per_case=m,decision_quadratic_sums=1)
    for m in (12,24,48):
        circ,out=shared(m,False)
        p,bs=solve(circ,out,0)
        assert p==expected(m,False) and sum(b.quadratic_sums for b in bs)==1
        emit('size',m=m,wires=4*m+1,p=p,decision_quadratic_sums=1)


def controls():
    rng=Random(63077)
    methods=Counter()
    for n in range(2,9):
        terms=[sum(1<<i for i in group) for d in range(4) for group in combinations(range(n),d)]
        for trial in range(16):
            f,g=({t for t in terms if rng.random()<.28} for _ in range(2))
            shift=rng.randrange(1,1<<n)
            circ,out=gates(n,f,g,[b.bit_length()-1 for b in bitlist(shift)],trial%2)
            p,bs=solve(circ,out)
            assert p==reference(circ,out)[0]
            methods.update(b.method for b in bs)
    emit('random',cases=112,statevector_matches=112,branch_methods=methods)

    # Independent nonlinear gradients have a genuine quartic product.
    f={1|2|4,8|16|32}
    h={1|8}
    assert projection(f,h,6) is not None
    ans=branch(f,h,6)
    assert 'derivative readout' not in ans.method
    assert ans.expectation==Fraction(7,8)
    assert not parity_planes(f,h,6)
    # Here the phase has a mixed derivative on the readout subspace.
    f,h={7},{3}
    assert projection(f,h,3) is None
    spec=walsh([(-1)**value(f,x) for x in range(8)])
    expected_avg=Fraction(sum(a*a*(-1)**value(h,w) for w,a in enumerate(spec)),64)
    assert branch(f,h,3).expectation==expected_avg
    emit('boundary',quartic_expectation='7/8',mixed_derivative_expectation=expected_avg)


if __name__=='__main__':
    rewrites()
    controls()
