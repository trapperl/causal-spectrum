"""R12: exact hierarchical signed interfaces.
A region is summarized by its external phase coefficients and signed weight.
No general polynomial-time claim; explicit state and pair-work budgets.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from heapq import heappush,heappop
from random import Random
from fractions import Fraction
from time import perf_counter
from bqp_experiment_v5 import bitlist,decision_polynomial,random_circuit,reference
from cancellation_geometry_v6 import dense_family,ring_oracle,candidates
from cancellation_geometry_v7 import cross_rank,packed_frontier
from cancellation_geometry_v9 import gap,transform
from cancellation_geometry_v10 import scramble
from cancellation_geometry_v11 import fast_order
from cancellation_geometry_v8 import stress

def pivots(f,S):
    """Pivot columns of the cross-cut coefficient matrix, using sparse GF2 rows.
    Projection onto these columns is injective on the entire row space."""
    rows=defaultdict(set)
    for m in f:
        a=m&S;b=m^a
        if a and b:rows[a].add(b)
    basis={}
    for _,row in sorted(rows.items()):
        row=set(row)
        while row:
            p=max(row)
            if p in basis:row^=basis[p]
            else:basis[p]=row;break
    return tuple(sorted(basis))

@dataclass
class Node:
    S:int
    cols:tuple
    left:object=None
    right:object=None
    @property
    def rank(self):return len(self.cols)
    @property
    def exponent(self):return min(self.rank,self.S.bit_count())

def leaf(f,x):return Node(x,pivots(f,x))
def parent(f,a,b):return Node(a.S|b.S,pivots(f,a.S|b.S),a,b)

def build(f,order,mode):
    if not order:return Node(0,())
    leaves=[leaf(f,x) for x in order]
    if mode=='chain':
        a=leaves[0]
        for b in leaves[1:]:a=parent(f,a,b)
        return a
    if mode=='balanced':
        def rec(l):
            if len(l)==1:return l[0]
            m=len(l)//2;return parent(f,rec(l[:m]),rec(l[m:]))
        return rec(leaves)
    # Adjacent agglomeration. Local scores combine boundary exposure and
    # predicted pair cost. Heap entries are invalidated when a node merges.
    nodes={i:a for i,a in enumerate(leaves)}
    before={i:i-1 if i else None for i in nodes}
    after={i:i+1 if i+1<len(leaves) else None for i in nodes}
    heap=[]
    def propose(i,j):
        if i is None or j is None:return
        a,b=nodes[i],nodes[j];p=parent(f,a,b)
        e=a.exponent+b.exponent
        score=(max(p.exponent,e-3),p.exponent,e,p.S.bit_count(),i,j)
        heappush(heap,(score,p))
    for i in range(len(leaves)-1):propose(i,i+1)
    k=len(leaves)
    while len(nodes)>1:
        score,p=heappop(heap);i,j=score[-2:]
        if i not in nodes or j not in nodes or after[i]!=j:continue
        a,b=before[i],after[j];del nodes[i],nodes[j]
        nodes[k]=p;before[k]=a;after[k]=b
        if a is not None:after[a]=k
        if b is not None:before[b]=k
        propose(a,k);propose(k,b);k+=1
    return next(iter(nodes.values()))

def tree_stats(root):
    todo=[(root,0)];r=e=d=0;n=0
    while todo:
        node,depth=todo.pop();n+=1;r=max(r,node.rank);d=max(d,depth)
        if node.left is not None:
            e=max(e,node.left.exponent+node.right.exponent)
            todo.extend(((node.left,depth+1),(node.right,depth+1)))
    return r,e,d,n

def group_order(f,v,refine=True):
    """Infer repeated quadratic supports, no planted labels."""
    bits=list(bitlist(v));P={a:a for a in bits}
    def root(a):
        while P[a]!=a:P[a]=P[P[a]];a=P[a]
        return a
    for _,a,b,_ in candidates(f,v):P[root(a)]=root(b)
    groups=defaultdict(list)
    for a in bits:groups[root(a)].append(a)
    order=[]
    for group in sorted(groups.values(),key=lambda g:(-len(g),min(g))):
        if not refine or len(group)==1:
            order.extend(sorted(group));continue
        mask=sum(group)
        local=frozenset(m for m in f if not m&~mask)
        pending=set(group);cut=0
        while pending:
            a=min(pending,key=lambda x:(cross_rank(local,cut|x),x))
            cut|=a;order.append(a);pending.remove(a)
    return order

@dataclass
class Stats:
    peak:int=0
    pairs:int=0
    live:int=0
    peak_live:int=0
    completed:int=0
    reason:str='complete'

class Capped(Exception):pass

def compile_merge(f,node):
    """Output bit0 = internal cross sign. Higher bits = projected parent
    boundary coefficients. Child-internal terms are already in their weights.
    Compile each output as a bilinear form in monomial truth features."""
    L=node.left.S;R=node.right.S;S=L|R
    slots={m:1<<(i+1) for i,m in enumerate(node.cols)}
    onlyL=defaultdict(int);onlyR=defaultdict(int);both=defaultdict(int)
    for m in f:
        a=m&L;b=m&R;c=m&~S
        if not a and not b:continue
        if c:
            if c not in slots:continue
            out=slots[c]
        elif a and b:out=1
        else:continue
        if not b:onlyL[a]^=out
        elif not a:onlyR[b]^=out
        else:both[a,b]^=out
    # Every right monomial used by a mixed output gets one truth slot.
    bs=sorted({b for a,b in both});idx={b:1<<i for i,b in enumerate(bs)}
    entries=defaultdict(lambda:defaultdict(int))
    for (a,b),out in both.items():
        for q in bitlist(out):entries[a][q]^=idx[b]
    return onlyL,onlyR,bs,entries

def merge(f,node,A,B,stats,state_cap,pair_cap):
    """A,B map projected signatures -> (signed weight, representative).
    Same signature implies identical cross phases against every outside
    assignment, so any representative is valid in the next merge."""
    count=len(A)*len(B)
    if stats.pairs+count>pair_cap:
        stats.reason='pair cap';raise Capped
    stats.pairs+=count
    L,R,bs,entries=compile_merge(f,node)
    def unary(terms,x):
        q=0
        for m,c in terms.items():
            if x&m==m:q^=c
        return q
    right=[]
    for w,y in B.values():
        truth=sum(1<<i for i,m in enumerate(bs) if y&m==m)
        right.append((w,y,unary(R,y),truth))
    out={}
    for u,x in A.values():
        p=unary(L,x);masks=defaultdict(int)
        for a,rows in entries.items():
            if x&a==a:
                for q,z in rows.items():masks[q]^=z
        forms=[(q,z) for q,z in masks.items() if z]
        for w,y,q,truth in right:
            key=p^q
            for k,z in forms:
                if (z&truth).bit_count()&1:key^=k
            sign=key&1;key>>=1
            weight=-u*w if sign else u*w
            if key in out:
                old,rep=out[key];out[key]=(old+weight,rep)
            else:
                out[key]=(weight,x|y)
                if len(out)>state_cap:
                    stats.reason='state cap (intermediate)';raise Capped
    out={k:z for k,z in out.items() if z[0]}
    assert len(out)<=1<<node.rank
    return out

def evaluate(f,root,state_cap=120000,pair_cap=3000000):
    stats=Stats()
    def rec(node):
        if node.left is None:
            x=node.S;out={}
            for a in (0,x):
                if not x and a==x and out:continue
                k=0
                if a:
                    for i,c in enumerate(node.cols):
                        if (x|c) in f:k|=1<<i
                w=-1 if x and a and x in f else 1
                if k in out:w+=out[k][0];a=out[k][1]
                out[k]=w,a
            out={k:z for k,z in out.items() if z[0]}
        else:
            # Evaluate larger subtree first to reduce simultaneous live tables.
            left,right=node.left,node.right
            if left.S.bit_count()>=right.S.bit_count():
                A=rec(left);B=rec(right)
            else:B=rec(right);A=rec(left)
            out=merge(f,node,A,B,stats,state_cap,pair_cap)
            stats.peak_live=max(stats.peak_live,stats.live+len(out))
            stats.live-=len(A)+len(B)
        stats.live+=len(out);stats.peak=max(stats.peak,len(out))
        stats.peak_live=max(stats.peak_live,stats.live)
        stats.completed+=1
        return out
    try:
        out=rec(root)
        assert set(out)<={0}
        ans=out.get(0,(0,0))[0]
        if 0 in f:ans=-ans
        return ans,stats
    except Capped:return None,stats

def test():
    rng=Random(1212);checks=0
    for n in range(1,10):
        v=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for i in range(35):
            f=frozenset(m for m in terms if rng.random()<.18)
            order=list(bitlist(v));rng.shuffle(order)
            for mode in ('chain','balanced','greedy'):
                root=build(f,order,mode)
                g,s=evaluate(f,root)
                assert g==gap(f,v),(n,f,mode,g,gap(f,v))
                checks+=1
            for _ in range(3):
                S=sum(x for x in order if rng.randrange(2))
                assert len(pivots(f,S))==cross_rank(f,S)
    print('PASS',checks,'exact tree counts; 945 rank checks',flush=True)

def report(label,f,v,order,mode,truth=None,state_cap=120000,pair_cap=3000000):
    t=perf_counter();root=build(f,order,mode);r,e,d,n=tree_stats(root);prep=perf_counter()-t
    t=perf_counter();g,s=evaluate(f,root,state_cap,pair_cap);dt=perf_counter()-t
    if g is not None and truth is not None:assert g==truth
    print(label,mode,'bits',v.bit_count(),'rank',r,'pair exponent bound',e,'depth',d,
          'peak',s.peak,'live',s.peak_live,'pairs',s.pairs,'nodes',s.completed,'/',n,
          'prep',round(prep,3),'solve',round(dt,3),s.reason,flush=True)
    return g,s

def structured():
    for k in (8,16,24,32,48):
        f,v=dense_family(k);f,_=scramble(f,v,1200+k)
        truth=ring_oracle(k);order=group_order(f,v)
        if k==24:
            report('unrefined dense',f,v,group_order(f,v,False),'balanced',truth)
        for mode in ('balanced','greedy'):
            g,s=report('scrambled dense',f,v,order,mode,truth)
        if k<=32:
            g,s=report('scrambled dense',f,v,order,'chain',truth)
            assert g is not None

def tree_family(depth):
    """At every internal node p, add x_p * parity(L) * parity(R).
    Each whole subtree talks to its ancestors through just its parity.
    The input is a flat cubic ANF, no tree metadata returned."""
    pos=0;f=set()
    def rec(d):
        nonlocal pos
        x=1<<pos;pos+=1
        if d==0:return x
        L,R=rec(d-1),rec(d-1)
        f.update(x|a|b for a in bitlist(L) for b in bitlist(R))
        return x|L|R
    v=rec(depth)
    return frozenset(f),v

def tree_oracle(depth):
    """Independent parity recursion, used only for verification."""
    w=[1,1]
    for _ in range(depth):
        z=[0,0]
        for a in (0,1):
            for b in (0,1):
                for x in (0,1):
                    z[a^b^x]+=w[a]*w[b]*(-1)**(x*a*b)
        w=z
    return sum(w)

def infer_parity_tree(f,v):
    """Recover a tree from the ANF alone via an exact structural certificate.
    Find a bit whose derivative on the region is a complete bipartite graph,
    try high incidence first, require residual terms to be wholly on one side.
    Returns None if not recognized. This is a restricted-family recognizer.
    """
    def rec(local,S):
        if S.bit_count()==1:return leaf(f,S)
        occ=defaultdict(list)
        for m in local:
            for x in bitlist(m):occ[x].append(m)
        for x,terms in sorted(occ.items(),key=lambda a:(-len(a[1]),a[0])):
            if not terms or any(m.bit_count()!=3 for m in terms):continue
            graph=defaultdict(int)
            for m in terms:
                a,b=bitlist(m^x);graph[a]|=b;graph[b]|=a
            if sum(graph)!=S^x:continue
            a=min(graph);L=graph[a];R=S^x^L
            if not L or not R:continue
            if any(graph[b]!=(R if b&L else L) for b in graph):continue
            remain=local-set(terms)
            if any(m&L and m&R for m in remain):continue
            l=rec(frozenset(m for m in remain if m&L),L)
            r=rec(frozenset(m for m in remain if m&R),R)
            if l is not None and r is not None:
                return parent(f,leaf(f,x),parent(f,l,r))
            # No backtracking across a large family of alternate trees.
            return None
        return None
    if not v:return Node(0,())
    return rec(f,v)

def leaf_order(root):
    if root.left is None:return [root.S]
    return leaf_order(root.left)+leaf_order(root.right)

def hierarchy_demo():
    for depth in (2,3,4,5,6,7):
        f,v=tree_family(depth);f,_=scramble(f,v,1220+depth)
        truth=tree_oracle(depth)
        if depth<=3:assert gap(f,v)==truth
        t=perf_counter();root=infer_parity_tree(f,v);prep=perf_counter()-t
        assert root is not None
        r,e,d,n=tree_stats(root);t=perf_counter();g,s=evaluate(f,root)
        assert g==truth
        print('inferred hierarchy','bits',v.bit_count(),'terms',len(f),'rank',r,
              'pair bound',e,'depth',d,'peak',s.peak,'live',s.peak_live,
              'pairs',s.pairs,'prep',round(prep,3),'solve',round(perf_counter()-t,3),flush=True)
        report('tree-ordered hierarchy',f,v,leaf_order(root),'chain',truth,
               state_cap=40000,pair_cap=1500000)
        if depth<=5:
            report('same scrambled hierarchy',f,v,list(bitlist(v)),'chain',truth,
                   state_cap=40000,pair_cap=1500000)

def random_control():
    for n in (12,18,24,36,48):
        rng=Random(1200+n);f=set()
        while len(f)<3*n:f.add(sum(1<<i for i in rng.sample(range(n),3)))
        f=frozenset(f);v=(1<<n)-1;order=list(bitlist(v))
        truth=gap(f,v) if n<=18 else None
        for mode in ('balanced','greedy','chain'):
            report('random sparse',f,v,order,mode,truth,state_cap=30000,pair_cap=1500000)

def circuit():
    for n,d,seed in ((8,75,912),(12,140,913),(12,140,914),(16,230,1112),(16,270,2027)):
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        f,v,h=decision_polynomial(g,n);p=reference(g,n)[0];target=(1-2*p)*(1<<(h//2))
        assert target.denominator==1;target=int(target)
        # Select an ordinary cancellation checkpoint by estimated width/work.
        F,V,s,H,C=transform(f,v,'axis')
        checkpoints=[(f,v,0)]+[a for i,a in enumerate(H) if i%10==9 or i==len(H)-1]
        A,B,S=min(checkpoints,key=lambda a:fast_order(*a[:2])[1:])
        assert target%(1<<S)==0;truth=target>>S
        print('circuit',n+1,seed,'original bits',v.bit_count(),'selected',B.bit_count(),
              'width',fast_order(A,B)[1],flush=True)
        for mode in ('balanced','greedy','chain'):
            report('circuit',A,B,list(bitlist(B)),mode,truth,state_cap=40000,pair_cap=2500000)

if __name__=='__main__':
    import sys
    if '--circuits' in sys.argv:circuit()
    elif '--controls' in sys.argv:random_control()
    elif '--hierarchy' in sys.argv:hierarchy_demo()
    else:test();structured()
