"""Round 13: selective rank surgery with cost-optimal ordered trees.

Minimize a rigorous join-work upper bound over all interval trees; then
use hotspots to propose exact local modifications, not a global rotation.
Search remains bounded and heuristic over representations and leaf orders.
"""
from collections import Counter, defaultdict
from itertools import combinations
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist, decision_polynomial, random_circuit, reference
from cancellation_geometry_v6 import product_lift, dense_family, ring_oracle
from cancellation_geometry_v7 import cross_rank
from cancellation_geometry_v9 import gap, mul, occs, axis_options, shear, transform
from cancellation_geometry_v10 import scramble
from cancellation_geometry_v11 import fast_order, decompose
from cancellation_geometry_v12 import (Node, pivots, evaluate, tree_stats, build,
    group_order, leaf_order, infer_parity_tree, tree_family, tree_oracle)
from cancellation_geometry_v8 import stress

def ordered_tree(f,order):
    """Exact dynamic program over interval trees for sum of rank-based bounds.
    DP includes every split, not merely dyadic or balanced splits.
    Cost is upper bound on pair evaluations, not wall-clock time.
    """
    n=len(order)
    if not n:return Node(0,()),0
    prefix=[0]
    for x in order:prefix.append(prefix[-1]|x)
    rank=[[0]*(n+1) for _ in range(n)]
    exp=[[0]*(n+1) for _ in range(n)]
    cost=[[0]*(n+1) for _ in range(n)]
    peak=[[0]*(n+1) for _ in range(n)]
    split=[[0]*(n+1) for _ in range(n)]
    for size in range(1,n+1):
        for i in range(n-size+1):
            j=i+size;S=prefix[j]^prefix[i]
            r=cross_rank(f,S);rank[i][j]=r;exp[i][j]=min(size,r)
            if size==1:continue
            best=None
            for k in range(i+1,j):
                e=exp[i][k]+exp[k][j]
                c=cost[i][k]+cost[k][j]+(1<<e)
                p=max(peak[i][k],peak[k][j],e)
                key=(c,p,abs(i+j-2*k),k)
                if best is None or key<best:best=key
            cost[i][j],peak[i][j],_,split[i][j]=best
    def rec(i,j):
        S=prefix[j]^prefix[i];cols=pivots(f,S)
        assert len(cols)==rank[i][j]
        if j==i+1:return Node(S,cols)
        k=split[i][j]
        return Node(S,cols,rec(i,k),rec(k,j))
    return rec(0,n),cost[0][n]

def tree_cost(t):
    if t.left is None:return 0
    return (1<<(t.left.exponent+t.right.exponent))+tree_cost(t.left)+tree_cost(t.right)

def hotspots(t,limit=5):
    """Select high-cost joins and their expensive child interfaces."""
    joins=[]
    def visit(x):
        if x.left is None:return
        a,b=x.left,x.right
        joins.append((a.exponent+b.exponent,x.S,a.S,b.S))
        visit(a);visit(b)
    visit(t)
    cuts=[]
    for e,S,a,b in sorted(joins,reverse=True):
        for c in sorted((a,b),key=lambda x:x.bit_count(),reverse=True):
            if c.bit_count()>1 and c not in cuts:cuts.append(c)
            if len(cuts)>=limit:return cuts
    return cuts

def partial_bridge(f,v,A,B):
    """Factor a selected rectangle, with 2 extra bits; exact scale -1."""
    s=1<<v.bit_length();t=s<<1
    F=f^mul(A,B)^{s|t}^frozenset(s|a for a in A)^frozenset(t|b for b in B)
    return F,v|s|t,-1

def rectangles(f,cut):
    """Find dense all-one submatrices from shared row/column patterns.
    Restrict enumeration to repeated rows or a pair of occupied rows.
    Never need to expand the full matrix into dense storage.
    """
    rows=defaultdict(set);cols=defaultdict(set)
    for m in f:
        a=m&cut;b=m^a
        if a and b:rows[a].add(b);cols[b].add(a)
    for transpose,table in ((False,rows),(True,cols)):
        groups=defaultdict(set)
        for a,bs in table.items():groups[frozenset(bs)].add(a)
        blocks=[(a,set(bs)) for bs,a in groups.items() if len(bs)>1 and len(a)>1]
        heavy=sorted(table,key=lambda x:(-len(table[x]),x))[:20]
        for a,b in combinations(heavy,2):
            common=table[a]&table[b]
            if len(common)<2:continue
            same={x for x,bs in table.items() if common<=bs}
            blocks.append((same,common))
        for A,B in blocks:
            if transpose:A,B=B,A
            yield frozenset(A),frozenset(B)

def insert_after(order,extra,support):
    # Put a new coordinate next to the middle of its participating variables.
    out=list(order);idx=[i for i,x in enumerate(out) if x&support]
    out.insert((idx[len(idx)//2]+1) if idx else len(out),extra)
    return out

def support(terms):
    out=0
    for m in terms:out|=m
    return out

def copy_split(f,v,x,selected):
    """Move selected occurrences of x to a copy z. Enforce z=x by summing t.
    Exact G(lift)=2G(original), even for noncontiguous selected occurrences.
    """
    assert selected and all(m&x for m in selected)
    z=1<<v.bit_length();t=z<<1
    F=(f-frozenset(selected))^frozenset((m^x)|z for m in selected)^{t|x,t|z}
    return F,v|z|t,-1

def candidates(f,v,order,cuts,mode='targeted',limit=24,copies=False,rankrot=False):
    """Use actual matrix occupancy to shortlist local manipulations.
    Matched random-cut control uses identical generators and budgets.
    """
    O=occs(f); proposals=[];seen=set()
    def add(F,V,k,kind,neworder,priority):
        if F==f and V==v:return
        key=(F,V)
        if key in seen:return
        seen.add(key)
        if max(map(int.bit_count,F),default=0)>3:return
        proposals.append((priority,kind,F,V,k,neworder))
    hot=Counter()
    pairs=Counter();rot=Counter();blocks={}
    for cut in cuts:
        for m in f:
            a=m&cut;b=m^a
            if not a or not b:continue
            for x in bitlist(m):hot[x]+=1
            if a.bit_count()==2:pairs[a]+=1
            if b.bit_count()==2:pairs[b]+=1
        for A,B in rectangles(f,cut):
            gain=len(A)*len(B)-len(A)-len(B)-1
            if gain>=-2:blocks[A,B]=gain
    axes=sorted(axis_options(f,v,O),key=lambda a:(-hot[a[0][1]]-hot[a[0][2]],a[0]))
    for (_,x,y),remove,ins in axes[:limit//3]:
        V=v^x^y
        add((f-remove)^ins,V,1,'axis',[a for a in order if a&V],-hot[x]-hot[y])
    for p,num in pairs.most_common(limit//3):
        if num<2:break
        F,V=product_lift(f,v,p);s=1<<v.bit_length();t=s<<1
        new=insert_after(insert_after(order,s,p),t,p|s)
        add(F,V,-1,'product',new,-num)
    for (A,B),gain in sorted(blocks.items(),key=lambda a:(-a[1],-len(a[0][0])*len(a[0][1]),sorted(a[0][0]),sorted(a[0][1])))[:limit//3]:
        F,V,k=partial_bridge(f,v,A,B);s=1<<v.bit_length();t=s<<1
        new=insert_after(insert_after(order,s,support(A)),t,support(B))
        add(F,V,k,'rectangle',new,-gain)
    # Local reversible shears x <- x XOR y. Score by shared derivative
    # support: two rows with similar patterns are natural XOR targets.
    focus=[x for x,_ in hot.most_common(20)]
    deriv={x:{m^x for m in O[x]} for x in O}
    for x in focus:
        for y in O:
            if x==y:continue
            overlap=len(deriv[x]&deriv[y])
            if overlap:rot[x,y]=overlap
    for (x,y),num in rot.most_common(limit//2):
        F=shear(f,x,{y})
        add(F,v,0,'rotation',order,-num)
    if rankrot:
        # A separate invertible linear map on each side cannot change
        # the cut rank. Focus on cross-cut rotations with measured leverage.
        # Neighboring terms and shared supports provide a bounded shortlist.
        adj=Counter()
        for m in f:
            for x,y in combinations(bitlist(m),2):
                adj[x,y]+=1;adj[y,x]+=1
        for cut in cuts[:3]:
            r=cross_rank(f,cut)
            choices=[]
            # O(n^2) inexpensive pair scores, <=48 exact rank tests per cut.
            for x in O:
                for y in O:
                    if bool(x&cut)==bool(y&cut):continue
                    overlap=len(deriv[x]&deriv[y])
                    score=4*overlap+adj[x,y]
                    if score:choices.append((-score,x,y))
            good=[]
            for _,x,y in sorted(choices)[:48]:
                F=shear(f,x,{y});delta=cross_rank(F,cut)-r
                if delta<0:good.append((delta,len(F),x,y,F))
            for delta,_,x,y,F in sorted(good,key=lambda q:q[:4])[:4]:
                add(F,v,0,'rankrot',order,delta)
    if copies:
        # Select a coordinate with occurrences both inside its region and
        # outside. Split only the cross-boundary occurrences, not all of x.
        options=[]
        for cut in cuts:
            for x,terms in O.items():
                remote=cut if not x&cut else v^cut
                chosen=frozenset(m for m in terms if m&remote)
                if len(chosen)<2 or len(terms-chosen)<2:continue
                options.append((min(len(chosen),len(terms-chosen)),x,chosen,remote))
        for num,x,chosen,remote in sorted(options,key=lambda a:(-a[0],a[1],sorted(a[2])))[:limit//3]:
            F,V,k=copy_split(f,v,x,chosen);z=1<<v.bit_length();t=z<<1
            new=insert_after(insert_after(order,z,support(chosen)&remote),t,x|z)
            add(F,V,k,'copy',new,-num)
    return proposals

def random_cuts(order,count,seed):
    rng=Random(seed);out=[]
    for _ in range(count):
        k=rng.randrange(2,len(order)) if len(order)>2 else 1
        out.append(sum(rng.sample(order,k)))
    return out

def proxy(F,V,oldcuts,oldv):
    """Cheap hotspot score, accounting for new variables on either side.
    New extras are not allowed to vanish from all candidate-cut estimates:
    choose the lower of both allocations, then full DP checks shortlist.
    """
    extra=V&~oldv
    es=[]
    for cut in oldcuts:
        C=cut&V
        r=min(cross_rank(F,C),cross_rank(F,C|extra)) if extra else cross_rank(F,C)
        es.append(min(r,C.bit_count()+extra.bit_count(),(V^C).bit_count()))
    return max(es,default=0),sum(1<<e for e in es),len(F)+V.bit_count()

def surgery(f,v,order,steps=3,mode='targeted',shortlist=3,copies=False,rankrot=False):
    """Exact scale accounting; compare all accepted moves with ordered DP.
    Stop if no strict upper-bound improvement. Return baseline and history.
    """
    root,base=ordered_tree(f,order);initial=(root,base)
    scale=0;history=[];attempts=Counter()
    for step in range(steps):
        cuts=hotspots(root)
        if not cuts or len(order)<3:break
        if mode=='random':cuts=random_cuts(order,len(cuts),1300+step)
        opts=candidates(f,v,order,cuts,copies=copies,rankrot=rankrot)
        for _,kind,*_ in opts:attempts[kind]+=1
        ranked=sorted(opts,key=lambda z:(proxy(z[2],z[3],cuts,v),z[0],z[1]))
        # Ensure one of each move kind has a chance, rather than letting
        # the cheap screening metric suppress whole categories.
        selected=ranked[:shortlist]
        for kind in ('axis','product','rectangle','rotation','copy','rankrot'):
            a=next((z for z in ranked if z[1]==kind),None)
            if a is not None and a not in selected:selected.append(a)
        best=None
        for _,kind,F,V,k,o in selected:
            assert len(o)==V.bit_count() and sum(o)==V
            T,c=ordered_tree(F,o)
            key=(c,len(F)+V.bit_count(),kind)
            if c<base and (best is None or key<best[0]):
                best=(key,F,V,k,o,T)
        if best is None:break
        (base,_,kind),f,v,k,order,root=best
        scale+=k;history.append((kind,v.bit_count(),base,scale))
    return f,v,scale,root,base,initial,history,dict(attempts)

def evaluate_report(label,f,t,truth=None,scale=0):
    start=perf_counter();g,s=evaluate(f,t,state_cap=40000,pair_cap=2500000)
    if g is not None and truth is not None:
        if scale>=0:assert g*(1<<scale)==truth
        else:assert g==truth*(1<<-scale)
    r,e,d,_=tree_stats(t)
    print(label,'bound',tree_cost(t),'rank',r,'join exponent',e,'depth',d,
        'peak',s.peak,'pairs',s.pairs,'solve',round(perf_counter()-start,3),s.reason,flush=True)
    return g,s

def tests():
    rng=Random(1313);checks=0
    for n in range(3,10):
        v=(1<<n)-1;bits=list(bitlist(v))
        terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(25):
            f=frozenset(m for m in terms if rng.random()<.17)
            truth=gap(f,v);order=bits[:];rng.shuffle(order)
            root,c=ordered_tree(f,order);assert c==tree_cost(root)
            g,s=evaluate(f,root);assert g==truth and s.pairs<=c
            assert c<=min(tree_cost(build(f,order,mode)) for mode in ('chain','balanced','greedy'))
            checks+=1
            for _,kind,F,V,k,o in candidates(f,v,order,hotspots(root),copies=True):
                got=gap(F,V)
                assert (got*(1<<k)==truth if k>=0 else got==truth*(1<<-k)),kind
                checks+=1
    print('PASS',checks,'exact DP and candidate checks',flush=True)

def compare(label,f,v,order,truth=None,steps=2,control=False):
    print('\nCASE',label,'bits',v.bit_count(),'terms',len(f),flush=True)
    for kind in ('chain','greedy'):
        evaluate_report(kind,f,build(f,order,kind),truth)
    start=perf_counter();root,c=ordered_tree(f,order)
    print('DP prep',round(perf_counter()-start,3),flush=True)
    evaluate_report('DP',f,root,truth)
    for mode in (('targeted','random') if control else ('targeted',)):
        start=perf_counter()
        F,V,k,t,b,_,hist,attempts=surgery(f,v,order,steps,mode)
        print(mode,'history',hist,'proposals',attempts,'prep',round(perf_counter()-start,3),flush=True)
        evaluate_report(mode,F,t,truth,k)

def demo():
    for k in (8,16,24):
        f,v=dense_family(k);f,_=scramble(f,v,1300+k)
        compare('dense',f,v,group_order(f,v),ring_oracle(k),control=k<=16)
    for n in (12,18,24,30):
        rng=Random(1400+n);f=set()
        while len(f)<3*n:f.add(sum(1<<i for i in rng.sample(range(n),3)))
        f=frozenset(f);v=(1<<n)-1
        compare('random sparse',f,v,list(bitlist(v)),gap(f,v) if n<=18 else None,control=True)

def circuits():
    for n,d,seed in ((8,75,912),(12,140,913),(12,140,914),(16,230,1112),(16,270,2027)):
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        f,v,h=decision_polynomial(g,n);p=reference(g,n)[0]
        target=(1-2*p)*(1<<(h//2));assert target.denominator==1;target=int(target)
        F,V,s,H,C=transform(f,v,'axis')
        checkpoints=[(f,v,0)]+[a for i,a in enumerate(H) if i%10==9 or i==len(H)-1]
        A,B,S=min(checkpoints,key=lambda a:fast_order(*a[:2])[1:])
        assert target%(1<<S)==0
        compare('circuit '+str((n+1,seed)),A,B,list(bitlist(B)),target>>S,steps=2)

def invariance_test():
    rng=Random(1350);count=0
    for n in range(4,11):
        v=(1<<n)-1;bits=list(bitlist(v))
        universe=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(100):
            f=frozenset(m for m in universe if rng.random()<.2)
            cut=sum(rng.sample(bits,rng.randrange(2,n)))
            x,y=rng.sample(list(bitlist(cut)),2)
            assert cross_rank(f,cut)==cross_rank(shear(f,x,{y}),cut)
            count+=1
    print('PASS',count,'within-side rank invariance checks',flush=True)

def rankrot_circuits():
    invariance_test()
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(16,270,2027)):
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        f,v,h=decision_polynomial(g,n);p=reference(g,n)[0]
        target=(1-2*p)*(1<<(h//2));assert target.denominator==1;target=int(target)
        F,V,s,H,C=transform(f,v,'axis')
        checkpoints=[(f,v,0)]+[a for i,a in enumerate(H) if i%10==9 or i==len(H)-1]
        A,B,S=min(checkpoints,key=lambda a:fast_order(*a[:2])[1:])
        assert target%(1<<S)==0;truth=target>>S;order=list(bitlist(B))
        print('RANKROT_CASE',n+1,seed,B.bit_count(),flush=True)
        t,b=ordered_tree(A,order);evaluate_report('DP',A,t,truth)
        for mode in ('targeted','random'):
            start=perf_counter()
            F,V,k,t,c,_,hist,attempts=surgery(A,B,order,steps=3,mode=mode,copies=True,rankrot=True)
            print(mode,'history',hist,'proposals',attempts,'prep',round(perf_counter()-start,3),flush=True)
            evaluate_report(mode,F,t,truth,k)

def copy_controls():
    # Fixed suite; no seed selection after inspecting results. All cases
    # small enough to verify original gaps independently by brute force.
    rng=Random(1331);stats=Counter()
    for seed in range(12):
        n=14;v=(1<<n)-1;order=list(bitlist(v));f=set()
        while len(f)<3*n:f.add(sum(rng.sample(order,3)))
        f=frozenset(f);truth=gap(f,v);root,b=ordered_tree(f,order)
        _,bs=evaluate(f,root)
        print('COPY_CONTROL',seed,'base',b,'pairs',bs.pairs,flush=True)
        for mode in ('targeted','random'):
            F,V,k,t,c,_,hist,attempts=surgery(f,v,order,steps=2,mode=mode,copies=True)
            g,s=evaluate_report(mode,F,t,truth,k)
            stats[mode+' improved']+=c<b
            stats[mode+' pair improved']+=s.pairs<bs.pairs
            stats[mode+' pair total']+=s.pairs
            stats[mode+' bound total']+=c
            for kind,*_ in hist:stats[mode+' '+kind]+=1
            print('history',hist,'proposals',attempts,flush=True)
        stats['base pair total']+=bs.pairs;stats['base bound total']+=b
    print('COPY_CONTROL_TOTAL',dict(stats),flush=True)

if __name__=='__main__':
    import sys
    if '--circuits' in sys.argv:circuits()
    elif '--copies' in sys.argv:tests();copy_controls()
    elif '--rankrot' in sys.argv:rankrot_circuits()
    else:tests();demo()
