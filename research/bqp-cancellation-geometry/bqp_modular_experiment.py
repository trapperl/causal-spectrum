"""Exact modular signed factor contraction, optional NumPy accelerator.
No floating point; reconstruct only the decision if the promise allows it.
Run alongside bqp_experiment_v5.py. No polynomial-time claim.
"""
from itertools import combinations
from fractions import Fraction
from math import isqrt
from time import perf_counter
import numpy as np
from bqp_experiment_v5 import (decision_polynomial,bitlist,random_circuit,Random,
                              reference,BudgetExceeded,Stats)


def elimination_order(poly,variables,max_width=24):
    graph={b:set() for b in bitlist(variables)}
    for m in poly:
        for a,b in combinations(bitlist(m),2):
            graph[a].add(b);graph[b].add(a)
    order=[];width=0
    while graph:
        def score(x):
            ns=graph[x]
            return (sum(b not in graph[a] for a,b in combinations(ns,2)),len(ns),x)
        x=min(graph,key=score);ns=graph.pop(x)
        width=max(width,len(ns)+1)
        if width>max_width:raise BudgetExceeded(f'modular factor width {width}')
        order.append(x)
        for a in ns:
            graph[a].discard(x);graph[a].update(ns-{a})
    return order,width


def mod_gap(poly,variables,order,p):
    """Signed factor graph contraction over F_p; intermediates <p^2<2^63."""
    factors=[];constant=1
    for m in poly:
        qs=tuple(bitlist(m))
        if not qs:constant=-constant;continue
        a=np.ones((2,)*len(qs),dtype=np.int64);a.flat[-1]=p-1
        factors.append((qs,a))
    for x in order:
        touched=[(q,a) for q,a in factors if x in q]
        factors=[(q,a) for q,a in factors if x not in q]
        if not touched:constant=constant*2%p;continue
        union=tuple(sorted({b for q,a in touched for b in q}))
        product=None
        for qs,a in sorted(touched,key=lambda t:len(t[0])):
            a=a.reshape(tuple(2 if b in qs else 1 for b in union))
            if product is None:product=a
            else:product=np.remainder(product*a,p)
        ax=union.index(x)
        result=np.remainder(product.sum(axis=ax),p)
        rest=tuple(b for b in union if b!=x)
        if rest:factors.append((rest,result))
        else:constant=constant*int(result)%p
        if constant==0:return 0
    assert not factors
    return constant%p


def primes():
    for p in range(2**31-1,2**30,-2):
        if all(p%d for d in range(3,isqrt(p)+1,2)):yield p


def possible(r,m,lo,hi):
    return (hi-r)//m >= -((r-lo)//m)


def modular_certificate(circuit,output=0,initial=0,max_width=24,verbose=False):
    poly,v,h=decision_polynomial(circuit,output,initial)
    order,width=elimination_order(poly,v,max_width)
    D=1<<(h//2);threshold=(D+2)//3
    r,m=0,1
    for p in primes():
        s=mod_gap(poly,v,order,p)
        r+=m*((s-r)*pow(m,-1,p)%p);m*=p
        pos=possible(r,m,threshold,D);neg=possible(r,m,-D,-threshold)
        if verbose:print(f'  modulus {m.bit_length()} bits: positive={pos}, negative={neg}',flush=True)
        if pos!=neg:return (not pos),Stats('modular',len(circuit),1<<width,m.bit_length())
        if not pos and not neg:raise ValueError('Circuit outside BQP promise')
        if m>2*D:raise AssertionError('CRT reconstruction should decide')


def test():
    from bqp_experiment_v5 import GapSolver, GapIntervalSolver, substitute, toggle
    rng=Random(456)
    for n in range(1,9):
        for _ in range(20):
            v=(1<<n)-1;poly=frozenset(m for m in range(1<<n) if rng.random()<.2)
            order,_=elimination_order(poly,v)
            truth=GapSolver().count(poly,v)
            assert mod_gap(poly,v,order,2147483647)==truth%2147483647
    print('160 exact modular signed-count checks passed')
    for n in range(1,11):
        v=(1<<n)-1
        terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(60):
            poly=frozenset(m for m in terms if rng.random()<.25)
            truth=sum((-1)**(sum(m&x==m for m in poly)%2) for x in range(1<<n))
            assert GapSolver(rotate=True).count(poly,v)==truth
    print('600 direct exhaustive affine-direction checks passed')
    rng=Random(44);poly={1};v=(1<<24)-1
    for _ in range(110):
        toggle(poly,sum(1<<q for q in rng.sample(range(1,24),3)))
    for q in range(1,24):poly=substitute(poly,1<<q,{1,1<<q})
    a=GapIntervalSolver(3000);b=GapIntervalSolver(3000,rotate=True)
    print('Hidden cancellation:',len(poly),'terms; old',a.count(poly,v),
          'nodes',a.nodes,'new',b.count(poly,v),'nodes',b.nodes)
    assert b.count(poly,v)==0 and b.nodes==1


if __name__=='__main__':
    test()
    rng=Random(2027);n=16
    g=[('H',q) for q in range(12)]+random_circuit(n,270,rng)+[('CCX',3,10,n)]
    t=perf_counter();answer,stats=modular_certificate(g,n,verbose=True)
    print('decision',answer,'stats',stats,'time',perf_counter()-t)
    expected,_=reference(g,n)
    assert answer==(expected>=Fraction(2,3))
    print('independent exact probability',expected)
