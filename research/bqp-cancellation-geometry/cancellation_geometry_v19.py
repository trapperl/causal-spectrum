"""R19: sameness-first boundary manufacture and exact interface reuse.

Factor repeated quadratic-vs-linear interactions across a cut over GF(2).
One constrained auxiliary product per independent pattern, not per monomial.
Cache local Fourier interfaces under verified coordinate permutations,
invertible boundary-basis changes, and phase shifts in boundary span.
"""
from collections import defaultdict,Counter
from itertools import combinations
from random import Random
from fractions import Fraction
from time import perf_counter
from bqp_experiment_v5 import bitlist,random_circuit,reference,substitute
from cancellation_geometry_v9 import gap
from cancellation_geometry_v12 import Node,pivots,build,parent,evaluate
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import tree_bound,search
from cancellation_geometry_v16 import checkpoint,outcome
from cancellation_geometry_v17 import planted
import cancellation_geometry_v18 as R18

def rank_factor(rows):
    """rows: quadratic monomial -> XOR mask of outside linear variables.
    Return pairs (quadratic ANF support, linear mask); exact GF2 factorization."""
    B={};vectors=[];polys=[]
    for p,z in sorted(rows.items()):
        choices=0
        while z:
            j=z.bit_length()-1
            if j in B:
                r,i=B[j];z^=r;choices^=1<<i
            else:
                i=len(vectors);vectors.append(z);polys.append(set())
                B[j]=z,i;choices^=1<<i;break
        for a in bitlist(choices):polys[a.bit_length()-1].add(p)
    return [(frozenset(p),z) for p,z in zip(polys,vectors)]

def manufacture(f,v,A,B):
    """Replace all cross cubic terms between A and B by quadratic links.
    Each rank-factor q(A)*l(B) becomes t*(u+q(A))+u*l(B).
    Summation over u,t multiplies signed gap by 2 per factor.
    Other terms remain untouched. Return augmented sides and provenance."""
    assert not A&B and not (A|B)&~v
    removed=set();left=defaultdict(int);right=defaultdict(int)
    for m in f:
        if m.bit_count()!=3 or m&~(A|B):continue
        a=m&A;b=m&B
        if not a or not b:continue
        removed.add(m)
        if a.bit_count()==2:left[a]^=b
        else:right[b]^=a
    F=set(f)-removed;info=[]
    for side,rows in ((0,left),(1,right)):
        for q,l in rank_factor(rows):
            u=1<<v.bit_length();t=u<<1;v|=u|t
            F^={t|u}
            F^={t|p for p in q}
            F^={u|x for x in bitlist(l)}
            if side==0:A|=u|t
            else:B|=u|t
            info.append((side,q,l,u,t))
    return frozenset(F),v,A,B,-len(info),info,len(removed)

def inferred_groups(f,v,min_size=6,threshold=3):
    """Strong pair co-occurrence in cubic support proposes local groups.
    Weak cubic links can subsequently be manufactured into boundaries."""
    c=Counter(p for m in f if m.bit_count()==3 for p in combinations(bitlist(m),2))
    groups=[]
    for (a,b),w in sorted(c.items()):
        if w<threshold:continue
        m=a|b;touch=[s for s in groups if s&m]
        for s in touch:groups.remove(s);m|=s
        groups.append(m)
    groups=[s for s in groups if s.bit_count()>=min_size];used=0
    for s in groups:used|=s
    if v&~used:groups.append(v&~used)
    return sorted(groups,key=lambda x:(-x.bit_count(),x))

def make_groups(f,v,groups,max_lifts=80):
    groups=list(groups);scale=0;details=[]
    for i in range(len(groups)-1):
        A=groups[i];B=0
        for x in groups[i+1:]:B|=x
        F,V,C,D,k,info,removed=manufacture(f,v,A,B)
        if len(info)-scale>max_lifts:return None
        for side,q,l,u,t in info:
            if side==0:groups[i]|=u|t
            else:
                support=0
                for p in q:support|=p
                j=max(range(i+1,len(groups)),key=lambda j:((groups[j]&support).bit_count(),-j))
                groups[j]|=u|t
        assert groups[i]==C
        f,v=F,V;scale+=k;details.append((removed,len(info)))
    assert all(sum(bool(m&S) for S in groups)<=1 for m in f if m.bit_count()==3)
    return f,v,groups,scale,details

def grouped_tree(f,groups):
    nodes=[build(f,list(bitlist(S)),'balanced') for S in groups]
    while len(nodes)>1:
        nodes=[parent(f,nodes[i],nodes[i+1]) if i+1<len(nodes) else nodes[i]
               for i in range(0,len(nodes),2)]
    return nodes[0]

def canonical_permutation(F,Q,n):
    """Color refinement using invariant cubic edges and boundary support.
    Ties may miss equivalences but cannot cause an incorrect cache hit."""
    edges=[(0,m) for m in F if m.bit_count()==3]
    union=set().union(*Q) if Q else set()
    edges += [(1,m) for m in union]
    inc=[[] for _ in range(n)]
    for kind,m in edges:
        for x in bitlist(m):inc[x.bit_length()-1].append((kind,m))
    colors=[0]*n
    for _ in range(n):
        sig=[(colors[i],tuple(sorted((kind,tuple(sorted(colors[x.bit_length()-1]
              for x in bitlist(m^(1<<i))))) for kind,m in inc[i]))) for i in range(n)]
        labels={a:j for j,a in enumerate(sorted(set(sig)))}
        new=[labels[a] for a in sig]
        if new==colors:break
        colors=new
    order=sorted(range(n),key=lambda i:(colors[i],i))
    return {1<<i:1<<j for j,i in enumerate(order)}

def rref(Q):
    B={}
    for q in Q:
        a=set(q)
        while a:
            p=max(a)
            if p in B:a^=B[p]
            else:B[p]=a;break
    for p in sorted(B):
        for q in B:
            if q>p and p in B[q]:B[q]^=B[p]
    return [frozenset(B[p]) for p in sorted(B,reverse=True)]

def reduce(poly,basis):
    p=set(poly);z=0
    for i,b in enumerate(basis):
        if max(b) in p:p^=b;z|=1<<i
    return frozenset(p),z

def canonical(F,Q,n):
    P=canonical_permutation(F,Q,n)
    def relabel(p):return frozenset(sum(P[x] for x in bitlist(m)) for m in p)
    F=relabel(F);Q=[relabel(q) for q in Q]
    basis=rref(Q)
    F,phase=reduce(F,basis);rows=[]
    for q in Q:
        residual,z=reduce(q,basis);assert not residual
        rows.append(z)
    return (n,F,tuple(basis)),phase,rows

def normalize_local(F,Q,n):
    """Sum a hidden local multiplier t with derivative u+g.
    t must not appear in the boundary. Substitute u=g everywhere, including
    the boundary signature; preserve degrees and signed weights exactly.
    Each successful elimination contributes a factor of 2.
    """
    V=(1<<n)-1;scale=0
    while True:
        outside=0
        for q in Q:
            for m in q:outside|=m
        changed=False
        for t in bitlist(V&~outside):
            deriv=frozenset(m^t for m in F if m&t)
            for u in sorted(m for m in deriv if m.bit_count()==1):
                if any(m&u for m in deriv-{u}):continue
                g=deriv-{u}
                f0=substitute(frozenset(m for m in F if not m&t),u,g)
                q0=[substitute(q,u,g) for q in Q]
                if max(map(int.bit_count,f0),default=0)>3 or any(
                    max(map(int.bit_count,q),default=0)>2 for q in q0):continue
                F,Q=f0,q0;V^=t|u;scale+=1;changed=True;break
            if changed:break
        if not changed:break
    P={x:1<<i for i,x in enumerate(bitlist(V))}
    def relabel(p):return frozenset(sum(P[x] for x in bitlist(m)) for m in p)
    return relabel(F),[relabel(q) for q in Q],V.bit_count(),scale

class Memo:
    def __init__(self,enabled=True):
        self.cache={};self.hits=0;self.misses=0;self.failed=0;self.gauss=0
        self.enabled=enabled;self.rotated=0;self.phase_hits=0;self.absorbed=0
    def local(self,f,node,limit=512,min_size=8):
        n=node.S.bit_count();r=node.rank;cap=limit.bit_length()-1-r
        if n<min_size:return None
        F,Q,raw=R18.boundary(f,node)
        F,Q,n,scale=normalize_local(F,Q,n)
        sign=-1 if 0 in F else 1;F=F-{0}
        key,phase,rows=canonical(F,Q,n)
        r=len(key[2]);cap=limit.bit_length()-1-r
        if r>8 or cap<0:return None
        if self.enabled and key in self.cache:
            values,meta=self.cache[key];self.hits+=1
            self.phase_hits+=bool(phase)
        else:
            _,F0,Q0=key
            W,kind=R18.discover(F0,n,cap)
            if W is None:self.failed+=1;return None
            result=R18.quadratic_fourier(F0,Q0,n,W,limit)
            if result is None:self.failed+=1;return None
            values,_,_=result;meta=(n,r,n-len(W),kind,1<<(r+n-len(W)))
            self.misses+=1;self.gauss+=meta[-1];self.rotated+=kind=='rotated'
            if self.enabled:self.cache[key]=(values,meta)
        # q_old = rows * q_canon, and F_old=F_canon+phase.q_canon.
        self.absorbed+=scale
        decode=R18.decoder(raw);out={}
        for s,w in enumerate(values):
            if not w:continue
            k=sum(((s&z).bit_count()&1)<<i for i,z in enumerate(rows))
            assert k not in out
            out[k]=(sign*(1<<scale)*(-w if (s&phase).bit_count()&1 else w),decode(k))
        return out,meta

def cached_evaluate(f,t,enabled=True,limit=512):
    # Single-threaded experimental adapter; restore original evaluator always.
    memo=Memo(enabled);old=R18.local;R18.local=memo.local
    try:result=R18.hybrid(f,t,limit=limit)
    finally:R18.local=old
    return result,memo

def repeated_family(n,b,seed=1902,cubic_links=True,phase_shift=False):
    rng=Random(seed);F,_=planted(n,2,seed);f=set();groups=[];links=[]
    for j in range(b):
        p=list(range(n));rng.shuffle(p)
        P={1<<i:1<<(j*n+p[i]) for i in range(n)}
        local={sum(P[x] for x in bitlist(m)) for m in F if m}
        q=P[1]|P[2];l=sum(P[1<<i] for i in range(2,n,2))
        if phase_shift and j%2:local^={q}
        f^=local;groups.append(sum(P.values()));links.append((q,l))
        if j:
            q0,l0=links[j-1]
            if cubic_links:f^={q0|x for x in bitlist(l)}
            else:f^={x|y for x in bitlist(l0) for y in bitlist(l)}
    return frozenset(f),(1<<(n*b))-1,groups

def tests():
    rng=Random(1901);count=Counter()
    for n in range(4,7):
        v=(1<<n)-1;terms=[a for a in range(1<<n) if a.bit_count()<=3]
        for _ in range(35):
            f=frozenset(a for a in terms if rng.random()<.22)
            A=(1<<(n//2))-1;B=v^A
            F,V,C,D,s,info,removed=manufacture(f,v,A,B)
            assert all(not (m&C and m&D) for m in F if m.bit_count()==3)
            assert Fraction(gap(F,V))*Fraction(2)**s==gap(f,v)
            count['manufacture']+=1
    for n in range(4,10):
        v=(1<<n)-1;terms=[a for a in range(1<<n) if a.bit_count()<=3]
        for _ in range(25):
            f=frozenset(a for a in terms if rng.random()<.15);t=build(f,list(bitlist(v)),'balanced')
            memo=Memo()
            for node in (t,t.left,t.right):
                z=memo.local(f,node,1024,0)
                if z:
                    A,_=z;assert {s:w for s,(w,_) in A.items()}==R18.brute_table(f,node)
                    count['canonical table']+=1
                # Second call must reuse identical calculation if first succeeded.
                z2=memo.local(f,node,1024,0)
                assert z==z2
            got,m=cached_evaluate(f,t)
            assert got[0]==gap(f,v) and got[1]==0
            count['cached contraction']+=1
    # Same internal polynomial, changed coordinate labels and boundary basis,
    # plus sign character. Check exact remapping with independent brute tables.
    for i in range(30):
        n=8;v=(1<<n)-1
        F,Q0=planted(n,1,19000+i)
        A=v;u=1<<n;w=u<<1
        q=frozenset({1|2,4});p=frozenset({8,16|32})
        f=F^frozenset(m|u for m in q)^frozenset(m|w for m in p)
        t=Node(A,pivots(f,A));memo=Memo()
        a=memo.local(f,t,1024,0)
        f2=f^q^frozenset(m|w for m in q)
        perm=list(range(n));rng.shuffle(perm);P={1<<i:1<<j for i,j in enumerate(perm)}
        P[u]=u;P[w]=w
        f2=frozenset(sum(P[x] for x in bitlist(m)) for m in f2)
        t2=Node(A,pivots(f2,A))
        b=memo.local(f2,t2,1024,0)
        if a and b:
            for tab,poly,node in ((a[0],f,t),(b[0],f2,t2)):
                assert {s:w for s,(w,_) in tab.items()}==R18.brute_table(poly,node)
            count['basis/phase permutation']+=1
            count['verified transformed hits']+=memo.hits
    print('PASS',dict(count),flush=True)

def bench():
    for n,b in ((12,4),(16,4),(20,4),(24,8),(32,8)):
        f,v,truthgroups=repeated_family(n,b)
        st=perf_counter();groups=inferred_groups(f,v)
        print('FAMILY',n,b,'inferred sizes',[S.bit_count() for S in groups],
              'correct groups',set(groups)==set(truthgroups),flush=True)
        r=make_groups(f,v,groups)
        if r is None:
            print('lift cap',flush=True);continue
        F,V,G,k,details=r;t=grouped_tree(F,G);prep=perf_counter()-st
        for mode in (False,True):
            start=perf_counter();result,memo=cached_evaluate(F,t,mode)
            a,e,ss,used,tries,drops=result
            print('MANUFACTURED',n,b,'mode',mode,'bits',V.bit_count(),'lift',-k,'details',details,
                  'gap',None if a is None else str(Fraction(a)*Fraction(2)**k),
                  'hits',memo.hits,'miss',memo.misses,'gauss',memo.gauss,'absorbed',memo.absorbed,'pairs',ss.pairs,
                  'peak',ss.peak,'prep',round(prep,3),'sec',round(perf_counter()-start,3),'reason',ss.reason,flush=True)
            if mode:assert a==prior
            else:prior=a
        # Same inferred blocks on original representation: no boundary rewrites.
        start=perf_counter();old=grouped_tree(f,groups);r0,m0=cached_evaluate(f,old,True)
        if r0[0] is not None and a is not None:assert r0[0]==Fraction(a)*Fraction(2)**k
        print('ORIGINAL',n,b,'reason',r0[2].reason,'hits',m0.hits,'gauss',m0.gauss,
              'pairs',r0[2].pairs,'sec',round(perf_counter()-start,3),flush=True)
    # Isolate ordinary permutation reuse without boundary manufacture.
    for n,b in ((16,8),(24,12),(32,16)):
        f,v,G=repeated_family(n,b,cubic_links=False)
        t=R18.clustered_tree(f,v)
        a,m=cached_evaluate(f,t,True)
        b0,m0=cached_evaluate(f,t,False)
        assert a[0]==b0[0]
        print('REUSE',n,b,'gap',a[0],'hits',m.hits,'misses',m.misses,
              'gauss',m.gauss,'without',m0.gauss,'reason',a[2].reason,flush=True)

def circuit_bench():
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(10,110,1402),(14,170,1404)):
        g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        p=reference(g,n)[0];f,v,den=checkpoint(g,n);root,_=ordered_tree(f,list(bitlist(v)))
        F,V,s,t,_,_,_=search(f,v,list(bitlist(v)),steps=2,initial=root);den/=Fraction(2)**s
        target=(1-2*p)*den
        print('CIRCUIT',seed,'bits',V.bit_count(),flush=True)
        st=perf_counter();base=R18.hybrid(F,t);btime=perf_counter()-st
        st=perf_counter();out,memo=cached_evaluate(F,t,True);sec=perf_counter()-st
        for z in (base,out):
            if z[0] is not None:assert z[0]==target and z[1]==0
        print('CIRCUIT BASE',seed,base[2].reason,'pairs',base[2].pairs,'sec',round(btime,3),flush=True)
        print('CIRCUIT NORMALIZED',seed,out[2].reason,'pairs',out[2].pairs,'hits',memo.hits,
              'gauss',memo.gauss,'absorbed',memo.absorbed,'sec',round(sec,3),flush=True)
        st=perf_counter();groups=inferred_groups(F,V,6,2)
        if len(groups)<=1:
            print('no inferred cut',flush=True);continue
        z=make_groups(F,V,groups,max_lifts=12)
        if z is None:
            print('manufacture budget exceeded','groups',[x.bit_count() for x in groups],flush=True);continue
        H,U,G,k,details=z;tt=grouped_tree(H,G)
        prep=perf_counter()-st;out,memo=cached_evaluate(H,tt,True)
        if out[0] is not None:assert Fraction(out[0])*Fraction(2)**k==target
        print('CIRCUIT MANUFACTURE',seed,'groups',[x.bit_count() for x in G],
              'details',details,'reason',out[2].reason,'pairs',out[2].pairs,'hits',memo.hits,
              'gauss',memo.gauss,'absorbed',memo.absorbed,'prep',round(prep,3),
              'total',round(perf_counter()-st,3),flush=True)

if __name__=='__main__':
    import sys
    if 'test' in sys.argv:tests()
    if 'bench' in sys.argv:bench()
    if 'circuits' in sys.argv:circuit_bench()
