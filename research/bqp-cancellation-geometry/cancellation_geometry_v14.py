"""R14: self-guided geometry by exact local cost certificates.

A candidate inherits the current contraction tree rather than requiring a
new interval optimization.  Unchanged cut matrices are reused exactly.
New coordinates are grafted onto regions selected by the input's own phase.
Bounded heuristic for choosing rewrites; exact gap and work certificates.
"""
from collections import Counter
from dataclasses import dataclass
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist, decision_polynomial, random_circuit, reference
from cancellation_geometry_v7 import cross_rank
from cancellation_geometry_v9 import gap, occs, transform
from cancellation_geometry_v11 import fast_order
from cancellation_geometry_v12 import Node, pivots, evaluate, leaf_order, tree_stats
from cancellation_geometry_v13 import (ordered_tree, tree_cost, hotspots, candidates,
    copy_split, surgery, insert_after, evaluate_report)
from cancellation_geometry_v8 import stress

@dataclass(frozen=True)
class Shape:
    S:int
    left:object=None
    right:object=None

def shape(t):
    if t.left is None:return Shape(t.S)
    return Shape(t.S,shape(t.left),shape(t.right))

def join(a,b):
    if a is None:return b
    if b is None:return a
    assert not a.S&b.S
    return Shape(a.S|b.S,a,b)

def prune(t,V):
    if t.left is None:return t if t.S&V else None
    return join(prune(t.left,V),prune(t.right,V))

def graft(t,anchor,x,after=True):
    """Attach new leaf/region to a particular existing subtree."""
    if t.S==anchor:return join(t,x) if after else join(x,t)
    assert anchor&t.S==anchor and t.left is not None
    if anchor&t.left.S==anchor:return join(graft(t.left,anchor,x,after),t.right)
    return join(t.left,graft(t.right,anchor,x,after))

def leaves(t):
    if t.left is None:return [t.S]
    return leaves(t.left)+leaves(t.right)

def inherited(t,V,order):
    """Keep all surviving splits. Insert new leaves beside their predecessor
    in the proposed order. Output has precisely the proposed leaf order."""
    t=prune(t,V)
    if t is None:
        for x in order:t=join(t,Shape(x))
        return t
    for i,x in enumerate(order):
        if t.S&x:continue
        prev=next((a for a in reversed(order[:i]) if a&t.S),None)
        if prev is None:t=graft(t,leaves(t)[0],Shape(x),False)
        else:t=graft(t,prev,Shape(x))
    assert leaves(t)==order
    return t

def all_nodes(t):
    yield t
    if t.left is not None:
        yield from all_nodes(t.left);yield from all_nodes(t.right)

def crossing(m,S):return bool(m&S) and bool(m&~S)

class LocalCosts:
    """For old cut C and new cut S with the same surviving old variables,
    all unchanged terms have identical crossing status and monomial splits.
    Thus if no deleted/added term crosses its respective cut, rank is unchanged.
    Otherwise update the old cross-term set and recompute rank on just that set.
    """
    def __init__(self,f,t):
        self.f=f;self.V=t.S
        self.old={n.S:(n.rank,frozenset(m for m in f if crossing(m,n.S)))
                  for n in all_nodes(t)}
        self.count=Counter()
    def scorer(self,F,V):
        removed=self.f-F;added=F-self.f;memo={}
        # Deleted bits are excluded from new cuts, inserted bits from old cuts.
        # Multiple old cuts can project to the same surviving bits; choose one.
        mapping={S&V:S for S in self.old}
        def rank(S):
            if S in memo:
                self.count['memo']+=1;return memo[S]
            C=mapping.get(S&self.V)
            if C is not None:
                r,old=self.old[C]
                minus=old&removed
                plus=frozenset(m for m in added if crossing(m,S))
                if not minus and not plus:
                    self.count['reused']+=1
                else:
                    r=cross_rank((old-minus)|plus,S)
                    self.count['updated']+=1
            else:
                r=cross_rank(F,S);self.count['fresh']+=1
            memo[S]=r;return r
        def cost(t):
            e=min(t.S.bit_count(),rank(t.S))
            if t.left is None:return e,0
            a,c=cost(t.left);b,d=cost(t.right)
            return e,c+d+(1<<(a+b))
        return rank,cost

def compile_tree(f,t):
    if t.left is None:return Node(t.S,pivots(f,t.S))
    return Node(t.S,pivots(f,t.S),compile_tree(f,t.left),compile_tree(f,t.right))

def direct_copies(f,v,root,limit=12):
    """Copies are proposed from actual subtrees, not arbitrary subsets.
    Find x outside a hot region S with multiple terms x*g(S).
    Moving those terms inside S localizes exactly that interaction.
    Try the equality multiplier near the copy or near its source.
    """
    O=occs(f);T=shape(root);opts=[];seen=set()
    cuts=hotspots(root,8)
    for S in cuts:
        for x,terms in O.items():
            if x&S:continue
            chosen=frozenset(m for m in terms if m^x and not (m^x)&~S)
            if len(chosen)<2 or len(chosen)==len(terms):continue
            key=(x,chosen)
            if key in seen:continue
            seen.add(key)
            # Rank reduction alone cannot predict the global benefit;
            # initial pressure score rewards concentrated interactions.
            opts.append((len(chosen),len(terms)-len(chosen),S,x,chosen))
    for _,__,S,x,chosen in sorted(opts,key=lambda q:(-q[0],-q[1],q[2],q[3]))[:limit]:
        F,V,k=copy_split(f,v,x,chosen);z=1<<v.bit_length();t=z<<1
        # Copies can be attached to a whole region, not just a leaf.
        yield 'region-copy',F,V,k,graft(T,S,join(Shape(z),Shape(t)))
        yield 'split-copy',F,V,k,graft(graft(T,S,Shape(z)),x,Shape(t))
        yield 'region-copy-before',F,V,k,graft(T,S,join(Shape(t),Shape(z)),False)

def local_search(f,v,order,steps=3,regions=True,reopt=True):
    """No candidate requires solving the phase or running full tree DP.
    A certified improving inherited tree is selected; only the winner may
    be reoptimized. Return counters of actual rank computations and reuse.
    """
    root,base=ordered_tree(f,order);scale=0;hist=[];counts=Counter()
    for _ in range(steps):
        if not v or not hotspots(root):break
        costs=LocalCosts(f,root);T=shape(root)
        opts=[]
        for _,kind,F,V,k,o in candidates(f,v,order,hotspots(root),copies=True,rankrot=True):
            opts.append((kind,F,V,k,inherited(T,V,o)))
        if regions:opts.extend(direct_copies(f,v,root))
        best=None;scorers={}
        for kind,F,V,k,t in opts:
            key=(F,V)
            if key not in scorers:scorers[key]=costs.scorer(F,V)
            _,score=scorers[key]
            _,c=score(t);counts['candidates']+=1
            key=(c,len(F)+V.bit_count(),kind)
            if c<base and (best is None or key<best[0]):
                best=(key,F,V,k,t)
        counts.update(costs.count)
        if best is None:break
        (c,_,kind),f,v,k,t=best
        root=compile_tree(f,t);assert tree_cost(root)==c
        order=leaves(t);scale+=k
        if reopt:
            root,base=ordered_tree(f,order);counts['winner_dp']+=1
            assert base<=c
        else:base=c
        hist.append((kind,v.bit_count(),c,base,scale))
    return f,v,scale,root,base,hist,dict(counts)

def tests():
    rng=Random(1414);checked=0;count=Counter()
    for n in range(4,10):
        bits=[1<<i for i in range(n)];v=sum(bits)
        universe=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(20):
            f=frozenset(m for m in universe if rng.random()<.18)
            order=bits[:];rng.shuffle(order)
            root,_=ordered_tree(f,order);T=shape(root);cost=LocalCosts(f,root)
            opts=[(kind,F,V,k,inherited(T,V,o)) for _,kind,F,V,k,o in
                  candidates(f,v,order,hotspots(root),copies=True,rankrot=True)]
            opts.extend(direct_copies(f,v,root))
            truth=gap(f,v)
            for kind,F,V,k,t in opts:
                rank,score=cost.scorer(F,V)
                for a in all_nodes(t):assert rank(a.S)==cross_rank(F,a.S)
                _,c=score(t)
                rt=compile_tree(F,t);assert c==tree_cost(rt)
                g,s=evaluate(F,rt);assert s.pairs<=c and g is not None
                assert (g*(1<<k)==truth if k>=0 else g==truth*(1<<-k))
                checked+=1
            count.update(cost.count)
    print('PASS',checked,'candidate/gap/tree checks',dict(count),flush=True)

def circuit_data(n,d,seed):
    if seed==2027:g,n=stress()
    else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
    f,v,h=decision_polynomial(g,n);p=reference(g,n)[0]
    target=(1-2*p)*(1<<(h//2));assert target.denominator==1;target=int(target)
    F,V,s,H,C=transform(f,v,'axis')
    checkpoints=[(f,v,0)]+[a for i,a in enumerate(H) if i%10==9 or i==len(H)-1]
    A,B,S=min(checkpoints,key=lambda a:fast_order(*a[:2])[1:])
    assert target%(1<<S)==0
    return A,B,target>>S

def bench():
    # Fixed held-out seeds, declared before running. Same budgets for both.
    cases=[(8,75,912),(12,140,914),(16,230,1112),(16,270,2027),
           (8,90,1401),(10,110,1402),(12,140,1403),(14,170,1404)]
    for n,d,seed in cases:
        f,v,truth=circuit_data(n,d,seed);order=list(bitlist(v))
        print('\nCASE',seed,'bits',v.bit_count(),'terms',len(f),flush=True)
        start=perf_counter();root,b=ordered_tree(f,order)
        print('base prep',round(perf_counter()-start,3),flush=True)
        evaluate_report('DP',f,root,truth)
        for mode in ('prior','inherited','region'):
            start=perf_counter()
            if mode=='prior':
                F,V,k,t,c,_,hist,counts=surgery(f,v,order,steps=3,copies=True,rankrot=True)
            else:
                F,V,k,t,c,hist,counts=local_search(f,v,order,3,regions=mode=='region')
            print(mode,'history',hist,'counts',counts,'search',round(perf_counter()-start,3),flush=True)
            evaluate_report(mode,F,t,truth,k)

def no_reopt():
    for n,d,seed in ((12,140,914),(8,90,1401),(10,110,1402),(12,140,1403),(14,170,1404)):
        f,v,truth=circuit_data(n,d,seed);order=list(bitlist(v))
        print('NO_REOPT_CASE',seed,'bits',v.bit_count(),flush=True)
        start=perf_counter();F,V,k,t,c,hist,counts=local_search(f,v,order,3,regions=True,reopt=False)
        print('local-only history',hist,'counts',counts,'search',round(perf_counter()-start,3),flush=True)
        evaluate_report('local-only',F,t,truth,k)

def controls():
    rng=Random(1418)
    total=Counter()
    for i in range(12):
        n=14;v=(1<<n)-1;order=list(bitlist(v));f=set()
        while len(f)<3*n:f.add(sum(rng.sample(order,3)))
        f=frozenset(f);truth=gap(f,v)
        t,b=ordered_tree(f,order);g,s=evaluate(f,t);assert g==truth
        total['base pairs']+=s.pairs;total['base bound']+=b
        F,V,k,t,c,hist,counts=local_search(f,v,order,3)
        g,z=evaluate(F,t);assert (g*(1<<k)==truth if k>=0 else g==truth*(1<<-k))
        total['new pairs']+=z.pairs;total['new bound']+=c
        total['bound improved']+=c<b;total['pairs improved']+=z.pairs<s.pairs
        total['region moves']+=sum(x[0].startswith('region') or x[0]=='split-copy' for x in hist)
        print('CONTROL',i,'base',b,s.pairs,'new',c,z.pairs,'history',hist,flush=True)
    print('CONTROL_TOTAL',dict(total),flush=True)

if __name__=='__main__':
    import sys
    if '--bench' in sys.argv:bench()
    elif '--local-only' in sys.argv:no_reopt()
    elif '--controls' in sys.argv:controls()
    else:tests()
