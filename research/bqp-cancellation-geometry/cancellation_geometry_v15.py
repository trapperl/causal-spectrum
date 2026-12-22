"""Round 15: reachable interface geometry, not only its linear span.

The boundary polynomial maps inside assignments to outside phase coefficients.
For cubic ANF this map is quadratic.  Decompose its quadratic support graph,
quotient out independent linear directions, and bound its actual image by
products of component sizes and sums of affine slice sizes. No signed
contraction is performed when evaluating the bound.
"""
from collections import Counter, defaultdict
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist
from cancellation_geometry_v8 import subassignments
from cancellation_geometry_v9 import gap
from cancellation_geometry_v12 import evaluate
from cancellation_geometry_v13 import ordered_tree, tree_cost, hotspots, candidates, evaluate_report
from cancellation_geometry_v14 import (shape, inherited, all_nodes, crossing,
    compile_tree, leaves, direct_copies, circuit_data, local_search)
from cancellation_geometry_v7 import cross_rank

def basis(vectors):
    B={}
    for v in vectors:
        while v:
            p=v.bit_length()-1
            if p in B:v^=B[p]
            else:B[p]=v;break
    return B

def reduce(v,B):
    # Canonical projection modulo the basis span, even with absent pivots.
    for p in sorted(B,reverse=True):
        if v>>p&1:v^=B[p]
    return v

def coeffs(f,S):
    cols={};D=defaultdict(int)
    for m in f:
        a=m&S;b=m^a
        if a and b:
            if b not in cols:cols[b]=1<<len(cols)
            D[a]^=cols[b]
    return {a:q for a,q in D.items() if q}

def exact_image(D,V):
    return {xor_at(D,a) for a in subassignments(V)}

def xor_at(D,a):
    v=0
    for m,q in D.items():
        if m&a==m:v^=q
    return v

def graph_components(D):
    adj=defaultdict(int)
    for a in D:
        if a.bit_count()==2:
            x,y=bitlist(a);adj[x]|=y;adj[y]|=x
    pending=set(adj);out=[]
    while pending:
        x=min(pending);todo=[x];pending.remove(x);V=0
        while todo:
            x=todo.pop();V|=x
            for y in bitlist(adj[x]):
                if y in pending:pending.remove(y);todo.append(y)
        out.append(V)
    return out

def component_bound(D,V,cover_cap=4,enum_cap=7):
    r=len(basis(D.values()));bound=1<<min(r,V.bit_count())
    if V.bit_count()<=enum_cap:return len(exact_image(D,V))
    # Greedy vertex cover of the quadratic feature graph.
    edges={a for a in D if a.bit_count()==2};C=0
    while edges and C.bit_count()<cover_cap:
        deg=Counter(x for e in edges for x in bitlist(e))
        x=max(deg,key=lambda x:(deg[x],-x));C|=x
        edges={e for e in edges if not e&x}
    if edges:return bound
    # Once cover variables are fixed, the remaining map is affine.
    # Count the size of each slice, upper bound the union by their sum.
    total=0
    for a in subassignments(C):
        linear=defaultdict(int)
        for m,q in D.items():
            if (m&C)&~a:continue
            x=m&~C
            if x:
                assert x.bit_count()==1
                linear[x]^=q
        total+=1<<len(basis(linear.values()))
        if total>=bound:return bound
    return total

def image_bound(D,cover_cap=4,enum_cap=7):
    """Certified upper bound. Independent linear features are quotiented
    out exactly; component images add as Minkowski sums in the quotient.
    The product of component cardinalities is an upper bound, not in
    general equality because their spans can overlap.
    """
    if not D:return 1
    r=len(basis(D.values()));V=0
    for m in D:V|=m
    cap=1<<min(r,V.bit_count())
    # All purely linear variables contribute a full, independent subspace.
    Q=0
    for m in D:
        if m.bit_count()==2:Q|=m
    L=basis(q for m,q in D.items() if not m&Q)
    if not Q:return 1<<r
    P={m:reduce(q,L) for m,q in D.items() if m&Q}
    P={m:q for m,q in P.items() if q}
    comps=graph_components(P);covered=0
    for C in comps:covered|=C
    # Newly isolated linear variables can be grouped for another exact rank.
    linear=basis(q for m,q in P.items() if not m&covered)
    total=1<<(len(L)+len(linear))
    for C in comps:
        local={m:q for m,q in P.items() if m&C}
        total*=component_bound(local,C,cover_cap,enum_cap)
        if total>=cap:return cap
    return min(total,cap)

def reach(f,S):return image_bound(coeffs(f,S))

def tree_bound(f,t):
    bs={n.S:reach(f,n.S) for n in all_nodes(t)}
    return sum(bs[n.left.S]*bs[n.right.S] for n in all_nodes(t) if n.left is not None),bs

class ReachCosts:
    """R14-style exact cut reuse. New cuts get fresh reachable bounds."""
    def __init__(self,f,root):
        self.f=f;self.V=root.S
        self.old={n.S:(reach(f,n.S),frozenset(m for m in f if crossing(m,n.S)))
                  for n in all_nodes(root)}
        self.count=Counter()
    def scorer(self,F,V):
        removed=self.f-F;added=F-self.f;memo={}
        mapping={S&V:S for S in self.old}
        def size(S):
            if S in memo:
                self.count['memo']+=1;return memo[S]
            C=mapping.get(S&self.V)
            if C is not None:
                b,old=self.old[C];minus=old&removed
                plus=frozenset(m for m in added if crossing(m,S))
                if minus or plus:
                    b=reach((old-minus)|plus,S);self.count['updated']+=1
                else:self.count['reused']+=1
            else:
                b=reach(F,S);self.count['fresh']+=1
            memo[S]=b;return b
        def cost(t):
            e=size(t.S)
            if t.left is None:return e,0
            a,c=cost(t.left);b,d=cost(t.right)
            return e,c+d+a*b
        return size,cost

def reachable_hotspots(t,bs,limit=5):
    joins=sorted((bs[n.left.S]*bs[n.right.S],n.S,n.left.S,n.right.S)
                 for n in all_nodes(t) if n.left is not None)
    out=[]
    for _,S,a,b in reversed(joins):
        for c in sorted((a,b),key=lambda x:(bs[x],x.bit_count(),x),reverse=True):
            if c.bit_count()>1 and c not in out:out.append(c)
            if len(out)>=limit:return out
    return out

def reachable_tree(f,order):
    """Globally minimize the certified reachable-image work bound for
    this fixed leaf order, using the same interval DP as R13."""
    n=len(order);pref=[0]
    for x in order:pref.append(pref[-1]|x)
    B=[[0]*(n+1) for _ in range(n)]
    C=[[0]*(n+1) for _ in range(n)]
    K=[[0]*(n+1) for _ in range(n)]
    for d in range(1,n+1):
        for i in range(n-d+1):
            j=i+d;S=pref[j]^pref[i];B[i][j]=reach(f,S)
            if d==1:continue
            c,_,k=min((C[i][k]+C[k][j]+B[i][k]*B[k][j],abs(i+j-2*k),k)
                      for k in range(i+1,j))
            C[i][j]=c;K[i][j]=k
    from cancellation_geometry_v12 import Node,pivots
    def rec(i,j):
        S=pref[j]^pref[i];cols=pivots(f,S)
        if j-i==1:return Node(S,cols)
        k=K[i][j];return Node(S,cols,rec(i,k),rec(k,j))
    return rec(0,n),C[0][n]

def search(f,v,order,steps=3,mode='reachable',initial=None):
    root=initial if initial is not None else ordered_tree(f,order)[0];base,bs=tree_bound(f,root);scale=0;hist=[];count=Counter()
    for _ in range(steps):
        cuts=reachable_hotspots(root,bs) if mode=='reachable' else hotspots(root)
        if not cuts:break
        co=ReachCosts(f,root);T=shape(root);opts=[]
        for _,kind,F,V,k,o in candidates(f,v,order,cuts,copies=True,rankrot=True):
            opts.append((kind,F,V,k,inherited(T,V,o)))
        opts.extend(direct_copies(f,v,root))
        best=None;scorers={}
        for kind,F,V,k,t in opts:
            key=(F,V)
            if key not in scorers:scorers[key]=co.scorer(F,V)
            _,score=scorers[key];_,c=score(t)
            count['candidates']+=1
            key=(c,len(F)+V.bit_count(),kind)
            if c<base and (best is None or key<best[0]):
                best=(key,F,V,k,t)
        count.update(co.count)
        if best is None:break
        (base,_,kind),f,v,k,t=best;scale+=k
        root=compile_tree(f,t);order=leaves(t)
        check,bs=tree_bound(f,root);assert check==base
        hist.append((kind,v.bit_count(),base,scale))
    return f,v,scale,root,base,hist,dict(count)

def tests():
    rng=Random(1515);ncheck=improved=exact=0
    for n in range(3,11):
        v=(1<<n)-1;bits=list(bitlist(v))
        universe=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(100):
            f=frozenset(m for m in universe if rng.random()<.18)
            S=sum(rng.sample(bits,rng.randrange(1,n)))
            D=coeffs(f,S);truth=len(exact_image(D,S))
            for enum in (0,3,7):
                b=image_bound(D,cover_cap=4,enum_cap=enum)
                assert truth<=b<=1<<min(S.bit_count(),cross_rank(f,S))
                ncheck+=1;improved+=b<1<<min(S.bit_count(),cross_rank(f,S));exact+=b==truth
    # Reuse checks on changed representations, compare all cuts to fresh.
    reuse=0
    for n in range(4,9):
        v=(1<<n)-1;bits=list(bitlist(v));u=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(10):
            f=frozenset(m for m in u if rng.random()<.2);rng.shuffle(bits)
            root,_=ordered_tree(f,bits);T=shape(root);C=ReachCosts(f,root);truth=gap(f,v)
            for _,kind,F,V,k,o in candidates(f,v,bits,hotspots(root),copies=True,rankrot=True):
                t=inherited(T,V,o);size,cost=C.scorer(F,V)
                for a in all_nodes(t):assert size(a.S)==reach(F,a.S)
                _,c=cost(t);rt=compile_tree(F,t);g,stats=evaluate(F,rt)
                assert stats.pairs<=c and (g*(1<<k)==truth if k>=0 else g==truth*(1<<-k))
                reuse+=1
    print('PASS',ncheck,'image bound checks',improved,'strict improvements',exact,'exact counts;',reuse,'rewrite/tree checks',flush=True)

def triangle_demo():
    # k independent triangles with pairwise product features. Each triangle
    # has three independent output coordinates, but only five reachable
    # vectors: zero, three units, and all three. Disjoint output supports
    # make the product bound exact. Deliberately structured example.
    for k in (1,2,4,8,16,32):
        S=(1<<(3*k))-1;f=set()
        for j in range(k):
            a,b,c=[1<<(3*j+i) for i in range(3)]
            for i,m in enumerate((a|b,a|c,b|c)):f.add(m|(1<<(3*k+3*j+i)))
        f=frozenset(f);r=cross_rank(f,S);z=reach(f,S)
        assert z==5**k and r==3*k
        if k<=4:assert len(exact_image(coeffs(f,S),S))==z
        print('TRIANGLES',k,'inside bits',3*k,'rank bound',1<<r,'reachable',z,'ratio',round((1<<r)/z,3),flush=True)

def report(label,f,root,truth,k=0):
    b,bs=tree_bound(f,root);r=tree_cost(root)
    print(label,'rank_bound',r,'reach_bound',b,'tightened cuts',sum(bs[n.S] < 1<<n.exponent for n in all_nodes(root)),flush=True)
    g,s=evaluate_report(label,f,root,truth,k)
    assert s.pairs<=b
    return g,s

def bench():
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(16,270,2027),
                     (8,90,1401),(10,110,1402),(12,140,1403),(14,170,1404),
                     (10,110,1501),(12,140,1502)):
        f,v,truth=circuit_data(n,d,seed);order=list(bitlist(v))
        print('\nCASE',seed,'bits',v.bit_count(),flush=True)
        root,_=ordered_tree(f,order);report('base',f,root,truth)
        for mode in ('rank','reachable'):
            start=perf_counter()
            if mode=='rank':F,V,k,t,c,hist,C=local_search(f,v,order,3,reopt=False)
            else:F,V,k,t,c,hist,C=search(f,v,order)
            print(mode,'history',hist,'prep',round(perf_counter()-start,3),'counts',C,flush=True)
            report(mode,F,t,truth,k)

def tree_bench():
    for n,d,seed in ((12,140,914),(16,230,1112),(16,270,2027),(14,170,1404),(12,140,1502)):
        f,v,truth=circuit_data(n,d,seed);order=list(bitlist(v))
        print('TREE_CASE',seed,'bits',v.bit_count(),flush=True)
        root,_=ordered_tree(f,order)
        report('rank-tree',f,root,truth)
        start=perf_counter();root,c=reachable_tree(f,order)
        assert c==tree_bound(f,root)[0]
        print('reach-tree prep',round(perf_counter()-start,3),flush=True)
        report('reach-tree',f,root,truth)
        start=perf_counter();F,V,k,t,c,hist,C=search(f,v,order,initial=root)
        print('reach-tree local history',hist,'prep',round(perf_counter()-start,3),flush=True)
        report('reach-tree local',F,t,truth,k)

def controls():
    rng=Random(1519);tot=Counter()
    for i in range(12):
        n=14;v=(1<<n)-1;order=list(bitlist(v));f=set()
        while len(f)<3*n:f.add(sum(rng.sample(order,3)))
        f=frozenset(f);truth=gap(f,v);root,_=ordered_tree(f,order)
        _,s=evaluate(f,root);tot['base pairs']+=s.pairs
        for mode in ('rank','reachable'):
            if mode=='rank':F,V,k,t,c,hist,C=local_search(f,v,order,3,reopt=False)
            else:F,V,k,t,c,hist,C=search(f,v,order)
            g,z=evaluate(F,t);assert (g*(1<<k)==truth if k>=0 else g==truth*(1<<-k))
            tot[mode+' pairs']+=z.pairs;tot[mode+' improved']+=z.pairs<s.pairs
            print('CONTROL',i,mode,'base',s.pairs,'pairs',z.pairs,'history',hist,flush=True)
    print('TOTAL',dict(tot),flush=True)

if __name__=='__main__':
    import sys
    if '--bench' in sys.argv:bench()
    elif '--controls' in sys.argv:controls()
    elif '--tree' in sys.argv:tree_bench()
    else:tests();triangle_demo()
