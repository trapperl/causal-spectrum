"""Exact checks using Python's standard library. Run from the research directory."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from random import Random
from bqp_experiment_v5 import reference
from circuit_winding import winding,cover,pin,quadratic_gap,fixed_rank


def exact_sum(poly,n):
    return sum((-1)**sum(m&x==m for m in poly) for x in range(1<<n))


def check_slices():
    rng=Random(6577)
    sliced=0
    for _ in range(300):
        n=rng.randrange(1,10)
        bits=[1<<i for i in range(n)]
        poly={sum(t) for deg in range(4) for t in combinations(bits,deg)
              if rng.random() < (0.3 if deg<3 else 0.08)}
        mask=cover(poly)
        free=sum(bits)^mask
        rank=fixed_rank(poly,mask)
        assert all(m.bit_count()<=2 or mask&m for m in poly)
        vals=Counter()
        for x in range(1<<n):
            vals[x&mask]+=(-1)**sum(m&x==m for m in poly)
        assert len(vals)==1<<mask.bit_count()
        for x,val in vals.items():
            v=quadratic_gap(pin(poly,mask,x),free)
            assert val==v and abs(v)<=1<<(free.bit_count()-rank//2)
            sliced+=1
        assert exact_sum(poly,n)==sum(vals.values())
    print('300 Boolean phases, all',sliced,'slices and fixed-rank bounds checked')


def panel(axis_first):
    rng=Random(42997)
    stats=Counter()
    early=[]
    for i in range(200):
        n=rng.randrange(3,8)
        o=rng.randrange(n)
        g=[]
        for _ in range(rng.randrange(8,30)):
            op=rng.choice(['H','H','X','CX','CCX','CCX'])
            g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        p=reference(g,o)[0]
        promise=abs(1-2*p)>=Q(1,3)
        for b in (0,1,16,1024):
            r=winding(g,o,budget=b,axis_first=axis_first)
            actual=r.denominator*(1-2*p)
            assert r.lower<=actual<=r.upper
            if promise and r.winding is not None:
                assert r.winding==int(p>Q(1,2))
        if not promise:
            stats['outside promise']+=1
        elif r.winding is None:
            stats['abstain']+=1
        elif r.evaluated==r.total:
            stats['complete']+=1
        else:
            stats['partial']+=1
            early.append((i,p,r))
    print('Earlier 200-circuit seed, caps 0/1/16/1024, axis-first',axis_first,'final cap counts',dict(stats))
    if early:
        print('First early decision',early[0])


def stress():
    from bqp_experiment_v5 import random_circuit
    g=[('H',q) for q in range(12)]+random_circuit(16,270,Random(2027))+[('CCX',3,10,16)]
    r=winding(g,16,budget=1024)
    p=reference(g,16)[0]
    assert r.lower<=r.denominator*(1-2*p)<=r.upper
    assert p==Q(16607,65536)
    print('Archived stress',len(g),'gates, reference',p,'pivots',r.pivots,
          'slices',r.evaluated,'of',r.total,'winding',r.winding)


def compositional():
    for n in range(1,6):
        N=1<<n
        rows=[]
        for x in range(N):
            A=[('X',i) for i in range(n) if x>>i&1]
            row=[]
            for y in range(N):
                B=[('CX',i,n) for i in range(n) if y>>i&1]
                w=winding(A+B,n).winding
                assert w==((x&y).bit_count()&1)
                row.append(1-2*w)
            rows.append(row)
        for i,a in enumerate(rows):
            for j,b in enumerate(rows):
                assert sum(x*y for x,y in zip(a,b))==(N if i==j else 0)
    print('All 1364 prefix/suffix pairs and Walsh row orthogonality through 5 data bits')
    assert winding([('X',10**8)],10**8).winding==1
    assert winding([('H',0)]).winding is None


if __name__=='__main__':
    check_slices()
    panel(False)
    panel(True)
    compositional()
    stress()
