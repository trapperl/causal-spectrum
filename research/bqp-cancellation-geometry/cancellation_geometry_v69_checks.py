"""Check sign propagation, interval soundness and the promised-input obstruction."""
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import random_circuit, reference
from cancellation_geometry_v8 import stress
from cancellation_geometry_v18 import walsh
from cancellation_geometry_v61_checks import emit
from cancellation_geometry_v69 import sector_bound, solve


def earlier_obstruction():
    for n in (6,14,30):
        gates=[('H',i) for i in range(n)]
        for i,j,k in combinations(range(n),3):
            gates.extend([('H',k),('CCX',i,j,k),('H',k)])
        gates.extend(('H',i) for i in range(n))
        gates.extend(('CX',i,0) for i in range(1,n))
        for flip in (0,1):
            g=gates+([('X',0)] if flip else [])
            ans=solve(g)
            assert ans.method=='symbolic observable' and ans.lower==ans.upper==flip
            if n==6:
                assert reference(g)[0]==flip
            emit('previous_width_obstruction',n=n,flip=flip,**asdict(ans))


def nonlinear_sector(r):
    a,b,out=4*r,4*r+1,4*r+2
    gates=[('H',i) for i in range(4*r)]
    for i in range(r):
        gates.extend([('CCX',i,r+i,a),('CCX',2*r+i,3*r+i,b)])
    return gates+[('CCX',a,b,out)],out


def algebra_controls():
    for r in (1,2,3):
        mask=(1<<r)-1
        def inner(z):
            return ((z&mask)&(z>>r)).bit_count()%2
        block=(1<<(2*r))-1
        sign=[1-2*(inner(x&block)*inner(x>>(2*r))) for x in range(1<<(4*r))]
        transform=walsh(sign)
        for w,a in enumerate(transform):
            if w&block and w>>(2*r):
                assert abs(a)==1<<(2*r-1)
        if r==2:
            # Every affine hyperplane in this small instance has both outputs.
            # The proof in the note gives the growing codimension bound.
            for form in range(1,len(sign)):
                for label in (0,1):
                    assert {v for x,v in enumerate(sign)
                            if (x&form).bit_count()%2==label}=={-1,1}
        emit('walsh_tail',r=r,coefficients_checked=(4**r-1)**2,
             squared_mass=Fraction((4**r-1)**2,4*16**r))
    for r in (1,2,3,8,16,32):
        g,out=nonlinear_sector(r)
        q=Fraction((1<<r)-1,2<<r)
        for flip in (False,True):
            circuit=g+([('X',out)] if flip else [])
            ans=solve(circuit,out)
            p=1-q*q if flip else q*q
            assert ans.method=='forced sector' and ans.lower<=p<=ans.upper
            assert ans.label==('YES' if flip else 'NO')
            cap=Fraction(1,2) if r==1 else q
            assert (ans.lower,ans.upper)==((1-cap,1) if flip else (0,cap))
            if r<=3:
                assert reference(circuit,out)[0]==p
            emit('decision_only',input_bits=4*r,r=r,probability=p,flip=flip,
                 label=ans.label,**asdict(ans))


def promise_only():
    g,out=nonlinear_sector(3)
    g.insert(-1,('X',12))
    for flip in (False,True):
        circuit=g+([('X',out)] if flip else [])
        ans=solve(circuit,out)
        expected=(Fraction(7,16),1) if flip else (0,Fraction(9,16))
        assert (ans.lower,ans.upper)==expected
        p=reference(circuit,out)[0]
        assert p==Fraction(193 if flip else 63,256)
        assert ans.label==('YES' if flip else 'NO')
        emit('straddles_half',flip=flip,reference=p,label=ans.label,**asdict(ans))


def general_controls():
    rng=Random(69029)
    routes=Counter()
    for n in range(3,9):
        for _ in range(32):
            gates=random_circuit(n,rng.randrange(10,85),rng)
            out,initial=rng.randrange(n),rng.randrange(1<<n)
            p=reference(gates,out,initial)[0]
            ans=solve(gates,out,initial)
            assert ans.lower<=p<=ans.upper
            if p<=Fraction(1,3):
                assert ans.label in ('NO','UNRESOLVED')
            if p>=Fraction(2,3):
                assert ans.label in ('YES','UNRESOLVED')
            routes[ans.method]+=1
    emit('gate_controls',matched_intervals=sum(routes.values()),routes=routes)
    # An H later erases the projected wire's definite value. Treating the
    # circuit as if the cut had actually been measured would be unsound.
    g=[('H',0),('H',1),('CX',0,1),('H',1),('H',0)]
    assert sector_bound(g,0,2) is None
    ans=solve(g,initial=2)
    assert ans.lower==ans.upper==reference(g,initial=2)[0]==1
    gates,out=stress()
    ans=solve(gates,out)
    assert ans.label=='UNRESOLVED'
    emit('archive',seed=2027,known_probability='16607/65536',label=ans.label)


if __name__=='__main__':
    earlier_obstruction()
    algebra_controls()
    promise_only()
    general_controls()
