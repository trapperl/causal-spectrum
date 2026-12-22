"""Distribution-level comparisons, previous failure, growing circuits and controls."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v18 import walsh
from cancellation_geometry_v24 import value
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v46 import random_chart
from cancellation_geometry_v51 import rewrite
from cancellation_geometry_v59_checks import gates
from cancellation_geometry_v61_checks import emit
from cancellation_geometry_v63 import solve as old_solve
from cancellation_geometry_v64 import projection, branch, solve, charts, sample_decision


def full_law(f,h,n):
    p=projection(f,h,n)
    if p is None:
        return False
    spectrum=walsh([(-1)**value(f,x) for x in range(1<<n)])
    k=len(p.forms)
    expected=[0]*(1<<k)
    for w,a in enumerate(spectrum):
        y=sum(((w&v).bit_count()%2)<<j for j,v in enumerate(p.forms))
        expected[y]+=a*a
    observed=[0]*(1<<k)
    for x in range(1<<n):
        if x & sum(p.pivots):
            continue
        for noise in range(1<<k):
            observed[p.sample(x,noise)]+=1<<n
    assert observed==expected
    if charts(p):
        assert branch(f,h,n).expectation==Fraction(sum(
            count*(-1)**value(p.chart,y) for y,count in enumerate(expected)),1<<(2*n))
    return True


def basic_checks():
    ans=branch({7},{3},3,0)
    assert ans.expectation==Fraction(3,4) and ans.method=='quadratic cosets'
    assert full_law({7},{3},3)
    triangle={3|8,5|8,6|8}
    p=projection(triangle,{3,4},4)
    assert full_law(triangle,{3,4},4)
    assert len(charts(p))==2
    assert all(p.sample(8,r).bit_count()%2 for r in range(8))
    assert not projection({7},{3,4},3)
    emit('controls',old_boundary=str(ans.expectation),triangle_cells=2,
         odd_parity_required=True,cubic_inside_measured_space='declined')


def random_checks():
    rng=Random(64000)
    accepted=declined=gate_count=0
    for n in range(2,8):
        terms=[sum(1<<i for i in group) for d in range(4) for group in combinations(range(n),d)]
        for trial in range(20):
            f,g=({t for t in terms if rng.random()<.27} for _ in range(2))
            h={t for t in g if t.bit_count()<3}
            if full_law(f,h,n):
                accepted+=1
            else:
                declined+=1
            shift=rng.randrange(1,1<<n)
            circ,out=gates(n,f,g,[b.bit_length()-1 for b in bitlist(shift)],trial%2)
            assert solve(circ,out)[0]==reference(circ,out)[0]
            gate_count+=1
    emit('random',laws_matched=accepted,cubic_outside_criterion=declined,
         gate_probabilities_matched=gate_count)


def family(m,common,flip,seed=None):
    n=(2*m+2 if common else 3*m+1)
    f,g=set(),set()
    for i in range(m):
        a,b=1<<(1+2*i),1<<(2+2*i)
        t=1<<(2*m+1+(0 if common else i))
        f.add(a|b|t)
        g.add(1|a|b)
    f.update((3,5))  # Branch z=1 shifts the first pair of frequencies by (1,1).
    if seed is not None:
        rows,dual=random_chart(n-1,Random(seed))
        f=rewrite(f,[1]+[r<<1 for r in rows])
        g=rewrite(g,[1]+[r<<1 for r in dual])
    return n,*gates(n,f,g,[0],flip)


def growing():
    for common in (False,True):
        for m in (1,3,12,48):
            for flip in (False,True):
                n,circ,out=family(m,common,flip)
                p,bs=solve(circ,out,0)
                diff=1 if common else Fraction(3,4)**(m-1)
                target=Fraction(1,2)-diff/4 if not common else Fraction(1,4)
                assert p==(1-target if flip else target)
                assert all(b.method=='quadratic cosets' for b in bs)
                if n<=10:
                    assert reference(circ,out)[0]==p
                prev=None
                if m in (1,3,12) and not flip:
                    try:
                        old,old_bs=old_solve(circ,out,0)
                    except Unsupported as e:
                        assert 'exceeds cap' in str(e)
                        prev='declined'
                    else:
                        assert old==p
                        prev=[b.method for b in old_bs]
                emit('family',m=m,wires=n,common=common,flip=flip,p=p,
                     cells=[b.cells for b in bs],table_entries=sum(b.table_entries for b in bs),
                     previous_at_zero_cap=prev)
    for m in (2,5,9):
        methods=Counter()
        for seed in range(64001,64005):
            flip=bool(seed%2)
            n,circ,out=family(m,True,flip,seed)
            p,bs=solve(circ,out,0)
            assert p==Fraction(3 if flip else 1,4)
            for b in bs:
                methods[b.method]+=1
            if n<=8:
                assert reference(circ,out)[0]==p
        emit('dense_common',m=m,wires=n,cases=4,methods=methods)


def sampling_controls():
    # Six independently switched triangles. Each block reads ab+cd, so its
    # four measured directions are present even though d is absent from F.
    m=6
    f,h=set(),set()
    for i in range(m):
        a,b,c,d,t=[1<<(5*i+j) for j in range(5)]
        f.update((a|b|t,a|c|t,b|c|t))
        h.update((a|b,c|d))
    proj=projection(f,h,5*m)
    assert proj is not None and charts(proj) is None
    rng=Random(64091)
    for _ in range(128):
        x=rng.getrandbits(5*m)
        y=proj.sample(x,rng.getrandbits(len(proj.forms)))
        # Decode the essential-coordinate output into pivot frequencies.
        w=sum(p for i,p in enumerate(proj.pivots) if y>>i&1)
        for i in range(m):
            switch=x>>(5*i+4)&1
            triple=w>>(5*i)&7
            assert (triple.bit_count()%2==1) if switch else (triple==0)
    labels=[]
    for flip in (False,True):
        _,circ,out=family(12,True,flip)
        label,estimate=sample_decision(circ,out,rng=Random(64089+flip))
        assert label==flip
        labels.append(str(estimate))
    emit('sampler',nonbipartite_switches=m,offset_checks=128,
         ordinary_chart_rule='declined',promised_estimates=labels,draws_per_branch=64)


if __name__=='__main__':
    sampling_controls()
    basic_checks()
    random_checks()
    growing()
