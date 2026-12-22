"""Cancellation Geometry R7: interaction-rank width and signed frontiers.
Exact experimental evaluator; not a general proof of P=BQP.

Cross-cut coefficient matrix R has rows indexed by nonempty prefix
monomials and columns by nonempty suffix monomials. The possible residual
phase shifts lie in its GF(2) row span, so at most 2^rank(R) survive as
distinct keys. Weighted frontier merges signs, eliminating cancellations.
"""
from collections import defaultdict
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist, random_circuit, decision_polynomial, reference
from cancellation_geometry_v6 import dense_family, ring_oracle, candidates
from bqp_modular_experiment import elimination_order


def cross_rank(poly, cut):
    """Rank of the cross-cut ANF coefficient matrix over GF(2)."""
    rows=defaultdict(list)
    cols={}
    for m in poly:
        a=m&cut;b=m^a
        if a and b:
            if b not in cols:cols[b]=len(cols)
            rows[a].append(cols[b])
    pivots={}
    for row in rows.values():
        x=sum(1<<i for i in row)  # distinct positions because ANF is unique
        while x:
            p=x.bit_length()-1
            if p in pivots:x^=pivots[p]
            else:pivots[p]=x;break
    return len(pivots)


def profile(poly, order):
    cut=0;ranks=[0]
    for q in order:
        cut|=q;ranks.append(cross_rank(poly,cut))
    return ranks


def signed_frontier(poly, variables, order=None, max_states=20000):
    """Return exact gap or None if capped, with measured frontier sizes.
    Key: nonconstant delta polynomial relative to the untouched suffix.
    Value: signed sum of all processed assignments inducing that delta.
    """
    order=list(bitlist(variables)) if order is None else list(order)
    assert len(order)==variables.bit_count() and sum(order)==variables
    baseline=set(poly)-{0};states={frozenset():-1 if 0 in poly else 1}
    sizes=[1]
    for q in order:
        if not states:return 0,sizes
        incident={m for m in baseline if m&q}
        baseline-=incident
        g={m^q for m in incident}
        next_states=defaultdict(int)
        for delta,w in states.items():
            d0=frozenset(m for m in delta if not m&q)
            derivative={m^q for m in delta if m&q}
            d1=d0^derivative^g
            next_states[d0]+=w
            next_states[d1-{0}]+= -w if 0 in d1 else w
            if len(next_states)>2*max_states:
                return None,sizes
        states={d:w for d,w in next_states.items() if w}
        sizes.append(len(states))
        if len(states)>max_states:return None,sizes
    assert not baseline and all(not d for d in states)
    return states.get(frozenset(),0),sizes


def packed_frontier(poly,variables,order=None,max_states=120000):
    """Same frontier using one integer per phase shift instead of a set.
    Precompute submonomials so the derivative is a sparse bit permutation.
    Constant term index is zero (sign bit).
    """
    order=list(bitlist(variables)) if order is None else list(order)
    assert len(order)==variables.bit_count() and sum(order)==variables
    monomials={0}
    for m in poly:
        x=m
        while x:
            monomials.add(x);x=(x-1)&m
    ms=sorted(monomials);idx={m:i for i,m in enumerate(ms)}
    keys={m:1<<i for i,m in enumerate(ms)}
    baseline=set(poly)-{0};states={0:-1 if 0 in poly else 1}
    sizes=[1]
    for q in order:
        if not states:return 0,sizes
        incident={m for m in baseline if m&q};baseline-=incident
        g=sum(keys[m^q] for m in incident)
        mapping={keys[m]:keys[m^q] for m in ms if m&q}
        mask=sum(mapping);memo={0:0};next_states=defaultdict(int)
        for delta,w in states.items():
            x=delta&mask;d0=delta^x
            if x not in memo:
                memo[x]=sum(mapping[b] for b in bitlist(x))
            d1=d0^memo[x]^g
            next_states[d0]+=w
            next_states[d1&~1]+= -w if d1&1 else w
        states={d:w for d,w in next_states.items() if w}
        sizes.append(len(states))
        if len(states)>max_states:return None,sizes
    assert not baseline and all(not d for d in states)
    return states.get(0,0),sizes


def brute(poly,v):
    return sum(1-2*(sum(m&x==m for m in poly)%2) for x in range(1<<v.bit_count()))


def test():
    rng=Random(2028)
    for n in range(1,11):
        v=(1<<n)-1
        terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(30):
            f=frozenset(m for m in terms if rng.random()<.2)
            order=list(bitlist(v));rng.shuffle(order)
            p=profile(f,order);g,s=signed_frontier(f,v,order)
            assert g==brute(f,v)
            assert packed_frontier(f,v,order)==(g,s)
            assert all(size<=1<<rank for size,rank in zip(s,p))
    print('PASS: 300 random cubic exact counts and per-cut rank bounds',flush=True)


def random_sparse(n,seed):
    rng=Random(seed);f=set()
    while len(f)<3*n:
        f.add(sum(1<<q for q in rng.sample(range(n),3)))
    return frozenset(f),(1<<n)-1


def geometric_order(poly,variables):
    """Group variables by shared quadratic supports, then greedily minimize
    cross-cut rank inside each group. Polynomial-time heuristic, not optimal.
    """
    parents={a:a for a in bitlist(variables)}
    def root(a):
        while parents[a]!=a:
            parents[a]=parents[parents[a]];a=parents[a]
        return a
    for _,a,b,_ in candidates(poly,variables):
        parents[root(a)]=root(b)
    groups=defaultdict(set)
    for a in parents:groups[root(a)].add(a)
    cut=0;order=[]
    for group in sorted(groups.values(),key=lambda g:(-len(g),min(g))):
        while group:
            a=min(group,key=lambda b:(cross_rank(poly,cut|b),b))
            cut|=a;order.append(a);group.remove(a)
    return order

def scrambled_demo():
    rng=Random(987)
    for k in (8,16,24):
        f,v=dense_family(k);bits=list(bitlist(v));perm=bits[:];rng.shuffle(perm)
        mapping=dict(zip(bits,perm))
        f=frozenset(sum(mapping[b] for b in bitlist(m)) for m in f)
        p=profile(f,bits)
        t=perf_counter();order=geometric_order(f,v)
        p2=profile(f,order);g,s=packed_frontier(f,v,order)
        assert g==ring_oracle(k)
        print(f'scrambled n={v.bit_count()}: rank {max(p)} -> {max(p2)}, '
              f'peak={max(s)}, exact gap={g}, ordering+solve={perf_counter()-t:.3f}',flush=True)


def stats(label, f,v,order,expected=None,cap=12000):
    t=perf_counter();p=profile(f,order);g,s=signed_frontier(f,v,order,max_states=cap)
    assert all(size<=1<<rank for size,rank in zip(s,p))
    if expected is not None and g is not None:assert g==expected
    print(f'{label}: n={v.bit_count()}, terms={len(f)}, max_rank={max(p)}, '
          f'peak_completed={max(s)}, cuts={len(s)-1}/{len(order)}, '
          f'gap={g}, sec={perf_counter()-t:.3f}',flush=True)
    return g,p,s


def demo():
    for k in (4,8,12,16,24,32):
        f,v=dense_family(k);order=list(bitlist(v))
        stats('structured contiguous',f,v,order,ring_oracle(k))
        mixed=order[::3]+order[1::3]+order[2::3]
        # Rank profile only for an intentionally poor order.
        print('  interleaved order maximum rank:',max(profile(f,mixed)),flush=True)
    for n in (12,18,24,36,48,72):
        f,v=random_sparse(n,800+n)
        order=list(bitlist(v))
        stats('random sparse natural',f,v,order)
        order,_=elimination_order(f,v,max_width=1000)
        stats('random sparse min-fill',f,v,order)
    for n,depth in ((6,50),(10,100),(14,180),(16,270)):
        rng=Random(2027)
        g=[('H',q) for q in range(min(n,12))]+random_circuit(n,depth,rng)+[('CCX',3,10 if n==16 else n-2,n)]
        f,v,h=decision_polynomial(g,n)
        order=list(bitlist(v));expected=reference(g,n)[0]
        target=(1-2*expected)*(1<<(h//2))
        assert target.denominator==1
        stats(f'circuit {n+1}q natural',f,v,order,int(target),cap=4000)
        t=perf_counter();g0,s=packed_frontier(f,v,order,max_states=120000)
        if g0 is not None:assert g0==int(target)
        print(f'  packed natural: peak={max(s)}, cuts={len(s)-1}/{len(order)}, result={g0}, sec={perf_counter()-t:.3f}',flush=True)
        order,_=elimination_order(f,v,max_width=1000)
        stats(f'circuit {n+1}q min-fill',f,v,order,int(target),cap=4000)
if __name__=='__main__':
    test();scrambled_demo();demo()
