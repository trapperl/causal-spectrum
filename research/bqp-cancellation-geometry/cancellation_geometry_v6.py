"""Cancellation geometry v6: exact structural lifting by common Boolean factors.

Research experiment, not a polynomial-time algorithm for BQP.
For a signed Boolean sum G(f), each lift adds two new bits (z,t).
The multiplier t imposes z=g(x) by destructive interference. Therefore
G(lifted f)=2*G(f), including when G(f)=0 or negative.

Dependencies: bqp_experiment_v5.py, bqp_modular_experiment.py (NumPy).
"""
from collections import Counter, defaultdict
from itertools import combinations
from random import Random
from time import perf_counter
from fractions import Fraction
from bqp_experiment_v5 import (bitlist, toggle, decision_polynomial, random_circuit,
                              reference, GapIntervalSolver, affine_direction)
from bqp_modular_experiment import elimination_order, mod_gap, primes

def parity_lift(poly, variables, a, b, shared):
    """Replace (a+b)*q with z*q, constrain z=a+b by summing t.

    'shared' contains monomials in q disjoint from a,b. Every required
    original monomial must exist. XOR arithmetic throughout.
    """
    assert a!=b and not (a&b) and a&variables and b&variables
    z=1<<variables.bit_length()
    t=z<<1
    f=set(poly)
    for m in shared:
        assert not m&(a|b)
        f.remove(a|m)
        f.remove(b|m)
        toggle(f,z|m)
    for m in (t|z,t|a,t|b):
        toggle(f,m)
    return frozenset(f),variables|z|t

def product_lift(poly,variables,pair):
    """Replace ab*q with z*q, constrain z=ab using t."""
    assert pair.bit_count()==2 and pair&variables==pair
    z=1<<variables.bit_length()
    t=z<<1
    affected=[m for m in poly if m&pair==pair and m.bit_count()==3]
    assert affected
    f=set(poly)
    for m in affected:
        f.remove(m);toggle(f,(m^pair)|z)
    for m in (t|z,t|pair):toggle(f,m)
    return frozenset(f),variables|z|t

def candidates(poly,variables):
    # Find pairs of variables with identical quadratic pieces in derivatives.
    holders=defaultdict(list)
    for m in poly:
        if m.bit_count()==3:
            for a in bitlist(m):holders[m^a].append(a)
    shared=defaultdict(set)
    for m,qs in holders.items():
        for a,b in combinations(sorted(qs),2):
            shared[a,b].add(m)
    return sorted(((len(ms),a,b,ms) for (a,b),ms in shared.items() if len(ms)>=4),
                  key=lambda x:(-x[0],x[1],x[2]))

def parity_factorize(poly,variables,max_steps=500):
    """Greedily introduce common parity coordinates if total cubic count drops.
    A threshold of four shared terms also reduces total term count.
    """
    lifts=0
    for _ in range(max_steps):
        cs=candidates(poly,variables)
        if not cs:break
        _,a,b,shared=cs[0]
        poly,variables=parity_lift(poly,variables,a,b,shared)
        lifts+=1
    return poly,variables,lifts

def repeated_products(poly,variables):
    """Greedy product lifting of pairs with at least two cubic occurrences."""
    pairs=Counter(a|b for m in poly if m.bit_count()==3
                  for a,b in combinations(bitlist(m),2))
    lifts=0
    for pair,_ in sorted(pairs.items(),key=lambda p:(-p[1],p[0])):
        if sum(m&pair==pair and m.bit_count()==3 for m in poly)>=2:
            poly,variables=product_lift(poly,variables,pair)
            lifts+=1
    return poly,variables,lifts

def factor_width(poly,variables):
    return elimination_order(poly,variables,max_width=10000)[1]

def exact_from_residues(poly,variables,scale=0,max_width=24,bit_bound=None):
    """Exact normalized gap by CRT. bit_bound is known bound on |G_original|.
    If no supplied bound, use all assignments of the original variables.
    Scale tracks the exact global factor 2^number_of_lifts.
    """
    order,width=elimination_order(poly,variables,max_width=max_width)
    bound=1<<(variables.bit_count()-2*scale) if bit_bound is None else 1<<bit_bound
    r,m=0,1
    for p in primes():
        value=mod_gap(poly,variables,order,p)*pow(pow(2,scale,p),-1,p)%p
        r+=m*((value-r)*pow(m,-1,p)%p);m*=p
        if m>2*bound:
            signed=r if r<=bound else r-m
            assert abs(signed)<=bound
            return signed,width,m.bit_length()
    raise RuntimeError("Prime stream exhausted")

def dense_family(k):
    """Dense three-way parity interaction with local cubic rings.
    The rings are not part of the common parity interaction.
    """
    groups=[[1<<(g*k+i) for i in range(k)] for g in range(3)]
    f=set()
    for a in groups[0]:
        for b in groups[1]:
            for c in groups[2]:toggle(f,a|b|c)
    for qs in groups:
        for i in range(k):toggle(f,qs[i]|qs[(i+1)%k]|qs[(i+2)%k])
    return frozenset(f),(1<<(3*k))-1

def ring_oracle(k):
    """Independent O(k) signed transfer DP, conditioned on group parity.
    Used ONLY to verify the structured family; not used by the lift solver.
    """
    assert k>=4
    weights=[0,0]
    for a,b in ((0,0),(0,1),(1,0),(1,1)):
        states={(a,b,a^b):1}
        for i in range(2,k):
            next_states=defaultdict(int)
            for (u,v,p),w in states.items():
                for x in (0,1):
                    next_states[v,x,p^x]+=w*(-1)**(u*v*x)
            states=next_states
        for (u,v,p),w in states.items():
            weights[p]+=w*(-1)**(u*v*a+v*a*b)
    return sum(weights[a]*weights[b]*weights[c]*(-1)**(a*b*c)
               for a in (0,1) for b in (0,1) for c in (0,1))


def rank_lift(poly,variables,cut):
    """Factor the cubic terms with exactly one variable in cut.
    Build an exact binary row-space basis; each row is the coefficient
    vector of a quadratic polynomial on the complement of the cut.
    Lift linear combinations of the original coordinates, not just
    identical rows. Other monomials are left untouched.
    """
    rows=defaultdict(set)
    for m in poly:
        a=m&cut
        if m.bit_count()==3 and a.bit_count()==1:rows[a].add(m^a)
    cols={m:i for i,m in enumerate(sorted({m for q in rows.values() for m in q}))}
    # Reduced vectors themselves are a valid basis. Coordinates of each
    # input row are determined during forward elimination.
    pivots={};basis=[];coords=defaultdict(int)
    for a,ms in sorted(rows.items()):
        r=sum(1<<cols[m] for m in ms)
        while r:
            p=r.bit_length()-1
            if p in pivots:
                i,b=pivots[p]
                r^=b;coords[i]^=a
            else:
                i=len(basis);basis.append(r);pivots[p]=(i,r)
                coords[i]^=a
                break
    if len(basis)>=len(rows):return poly,variables,0,len(basis)
    f=set(poly);lifts=0;column_list=sorted(cols,key=cols.get)
    for a,ms in rows.items():
        for m in ms:f.remove(a|m)
    for i,r in enumerate(basis):
        combo=coords[i]
        if combo.bit_count()==1:z=combo
        else:
            z=1<<variables.bit_length();t=z<<1
            variables|=z|t;lifts+=1
            toggle(f,t|z)
            for a in bitlist(combo):toggle(f,t|a)
        for bit in bitlist(r):
            toggle(f,z|column_list[bit.bit_length()-1])
    return frozenset(f),variables,lifts,len(basis)


def automatic_rank_lift(poly,variables):
    """Infer candidate cuts from overlapping quadratic derivative supports.
    Only exact rank reductions are applied. No family-specific input.
    """
    parent={a:a for a in bitlist(variables)}
    def root(a):
        while a!=parent[a]:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for _,a,b,_ in candidates(poly,variables):
        parent[root(a)]=root(b)
    cuts=defaultdict(int)
    for a in parent:cuts[root(a)]|=a
    lifts=0; ranks=[]
    for cut in sorted(cuts.values(),key=lambda x:(-x.bit_count(),x)):
        if cut.bit_count()<2:continue
        f,v,s,r=rank_lift(poly,variables,cut)
        if s:
            poly,variables=f,v;lifts+=s;ranks.append(r)
    return poly,variables,lifts,ranks

def rank_cut_probe(poly,variables):
    """Deterministic multi-cut heuristic; compare widths, retain baseline."""
    vs=list(bitlist(variables));rng=Random(31)
    cuts=[sum(vs[i:i+size]) for size in (16,32,64,128) for i in range(0,len(vs),size)]
    cuts.extend(sum(x for x in vs if rng.random()<p) for p in (.2,.5,.8) for _ in range(8))
    best=factor_width(poly,variables);improvements=0
    for cut in cuts:
        f,v,s,r=rank_lift(poly,variables,cut)
        if s:
            w=factor_width(f,v)
            if w<best:best=w;improvements+=1
    return best,len(cuts),improvements


def test():
    rng=Random(812)
    def brute(f,v):
        return sum((-1)**(sum(m&x==m for m in f)%2) for x in range(1<<v.bit_length()))
    for n in range(4,9):
        v=(1<<n)-1
        for _ in range(20):
            a,b=1,2
            shared=set(rng.sample([m for m in range(4,1<<n,4) if m.bit_count()<=2],1))
            f={m for m in range(1<<n) if m.bit_count()<=3 and rng.random()<.2}
            for m in shared:f.update((a|m,b|m))
            f=frozenset(f)
            F,V=parity_lift(f,v,a,b,shared)
            assert brute(F,V)==2*brute(f,v)
            p=next((m for m in f if m.bit_count()==3),None)
            if p:
                pair=sum(list(bitlist(p))[:2])
                F,V=product_lift(f,v,pair)
                assert brute(F,V)==2*brute(f,v)
    for k in (4,5):
        f,v=dense_family(k);F,V,s=parity_factorize(f,v)
        expected=brute(f,v)
        result,*_=exact_from_residues(F,V,s)
        assert result==expected
    print('PASS: 100 randomized parity/product lift pairs and two full dense family checks',flush=True)
    for _ in range(100):
        n=8;v=(1<<n)-1;cut=15
        q=[(1<<4)|(1<<5),(1<<6)|(1<<7)]
        f={m for m in range(1<<n) if m.bit_count()==3 and (m&cut).bit_count()!=1 and rng.random()<.15}
        for a in bitlist(cut):
            for m in q:
                if rng.randrange(2):f.add(a|m)
        f=frozenset(f)
        F,V,s,r=rank_lift(f,v,cut)
        assert brute(F,V)==(brute(f,v)<<s)
    print('PASS: 100 randomized binary rank-lift checks',flush=True)

def demo():
    for k in (4,6,8,12,16,24):
        f,v=dense_family(k); start=perf_counter(); F,V,s=parity_factorize(f,v)
        lift_seconds=perf_counter()-start
        w0=factor_width(f,v);w1=factor_width(F,V)
        t=perf_counter()
        result,_,bits=exact_from_residues(F,V,s)
        assert result==ring_oracle(k)
        print(f'ring k={k}: variables {v.bit_count()} -> {V.bit_count()}, terms {len(f)} -> {len(F)}, '
              f'width {w0} -> {w1}, lifts={s}, gap={result}, CRT bits={bits}, lift+solve={lift_seconds+perf_counter()-t:.3f}s',flush=True)
        if k>=16:
            t=perf_counter();old=GapIntervalSolver(max_nodes=3000,rotate=True);value=old.count(f,v)
            print(f'  v5 interval: {value}, nodes={old.nodes}, time={perf_counter()-t:.3f}s',flush=True)
    for k in (8,16,24):
        f,v=dense_family(k);t=perf_counter()
        F,V,s,ranks=automatic_rank_lift(f,v)
        result,width,_=exact_from_residues(F,V,s)
        assert result==ring_oracle(k) and ranks==[1,1,1]
        print(f'automatic rank lift k={k}: {v.bit_count()} -> {V.bit_count()} variables, '
              f'terms {len(f)} -> {len(F)}, width={width}, lifts={s}, '
              f'lift+solve={perf_counter()-t:.3f}s',flush=True)
    rng=Random(2027);n=16
    g=[('H',q) for q in range(12)]+random_circuit(n,270,rng)+[('CCX',3,10,n)]
    f,v,h=decision_polynomial(g,n)
    print("stress rank cut probe:",rank_cut_probe(f,v),flush=True)
    for method in (parity_factorize,repeated_products):
        F,V,s=method(f,v)
        w=factor_width(F,V)
        print(f'stress {method.__name__}: {v.bit_count()} -> {V.bit_count()} variables; '
              f'width {factor_width(f,v)} -> {w}; lifts={s}',flush=True)
        if w<=23:
            t=perf_counter()
            result,_,bits=exact_from_residues(F,V,s,bit_bound=h//2)
            expected,_=reference(g,n)
            assert Fraction(1,2)-Fraction(result,2**(h//2+1))==expected
            print(f'  exact p={expected}; seconds={perf_counter()-t:.3f}',flush=True)
if __name__=='__main__':
    test()
    demo()
