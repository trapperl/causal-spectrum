"""R18: local quadratic Fourier interfaces, exact signed contraction.

Boundary signature q: S -> GF(2)^r. Its coordinate polynomials have degree <=2.
Walsh(w)[t] = gap(f_S + t.q). All Fourier gaps share one cubic tensor, so a
verified quadratic subspace of codimension k solves the whole interface using
2^(r+k) quadratic sums. Formal monomial representatives avoid reconstructing
actual assignments. No general polynomial-time claim.
"""
from itertools import combinations
from collections import Counter,defaultdict
from random import Random
from time import perf_counter
from math import isqrt
from fractions import Fraction
from bqp_experiment_v5 import bitlist,random_circuit,reference
from cancellation_geometry_v9 import gap
from cancellation_geometry_v12 import Node,Stats,Capped,build,parent,pivots,merge,compile_merge,evaluate
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import tree_bound,search
from cancellation_geometry_v16 import checkpoint,outcome
from cancellation_geometry_v17 import (planted,compact,packed_tensor,recover,verify,
    complement,span,batch_values,qgap)

def walsh(a):
    a=list(a);h=1
    while h<len(a):
        for i in range(0,len(a),2*h):
            for j in range(i,i+h):
                x,y=a[j],a[j+h];a[j],a[j+h]=x+y,x-y
        h*=2
    return a

def boundary(f,node):
    """Internal phase (without global constant) and projected cross phases."""
    S=node.S;idx={x:1<<i for i,x in enumerate(bitlist(S))}
    F=set();Q=[set() for _ in node.cols];slots={m:i for i,m in enumerate(node.cols)}
    raw=defaultdict(int)
    for m in f:
        a=m&S;b=m^a
        if not a:continue
        if b and b not in slots:continue
        z=sum(idx[x] for x in bitlist(a))
        if not b:F.add(z)
        else:
            Q[slots[b]].add(z)
            raw[a]^=1<<slots[b]
    return frozenset(F),[frozenset(q) for q in Q],raw

def decoder(raw):
    """Linear right inverse on the reachable signature span.
    Returns formal monomial feature sets, not necessarily actual assignments."""
    B={}
    for m,z in raw.items():
        rep={m}
        while z:
            p=z.bit_length()-1
            if p in B:
                a,b=B[p];z^=a;rep^=b
            else:B[p]=z,rep;break
    def decode(z):
        rep=set()
        while z:
            p=z.bit_length()-1
            a,b=B[p];z^=a;rep^=b
        return frozenset(rep)
    return decode

def axis_W(F,n,cap):
    C=set(m for m in F if m.bit_count()==3);cover=0
    while C:
        if cover.bit_count()==cap:return None
        count=Counter(x for m in C for x in bitlist(m))
        x=max(count,key=lambda x:(count[x],-x));cover|=x
        C={m for m in C if not m&x}
    return list(bitlist(((1<<n)-1)^cover))

def discover(F,n,cap):
    W=axis_W(F,n,cap)
    if W is not None:return W,'axis'
    M=packed_tensor(F,n)
    for k in range(1,min(3,cap)+1):
        W,_,_=recover(M,n,k)
        if W is not None:
            assert verify(M,W,n)
            return W,'rotated'
    return None,'none'

def coeff(f,points,n,d,pairs):
    if not f:return [0,0]+[0]*d
    b=batch_values(f,points,n);c=b&1
    L=((b>>1)&((1<<d)-1))^(((1<<d)-1) if c else 0)
    rr=[0]*d
    for t,(i,j) in enumerate(pairs,1+d):
        if ((b>>t)&1)^c^((L>>i)&1)^((L>>j)&1):
            rr[i]|=1<<j;rr[j]|=1<<i
    return [c,L]+rr

def quadratic_fourier(F,Q,n,W,limit):
    """One local basis, all boundary frequencies. Integer arithmetic.
    Also return triangle bound per frequency from exact quadratic contributions."""
    r=len(Q);C=complement(W,n);k=len(C);d=len(W)
    if (1<<(r+k))>limit:return None
    pairs=list(combinations(range(d),2))
    P=[0]+W+[W[i]^W[j] for i,j in pairs]
    spectrum=[0]*(1<<r);absolute=[0]*(1<<r)
    for a in span(C):
        points=[a^x for x in P]
        data=coeff(F,points,n,d,pairs);rhs=[coeff(q,points,n,d,pairs) for q in Q]
        prev=0
        for j in range(1<<r):
            t=j^(j>>1)
            if j:
                u=(t^prev).bit_length()-1
                data=[a^b for a,b in zip(data,rhs[u])]
            val=qgap(data[2:],data[1],data[0])
            spectrum[t]+=val;absolute[t]+=abs(val);prev=t
    values=walsh(spectrum)
    assert all(v%(1<<r)==0 for v in values)
    return [v>>r for v in values],spectrum,absolute

def local(f,node,limit=512,min_size=8):
    n=node.S.bit_count();r=node.rank
    cap=limit.bit_length()-1-r
    if n<min_size or cap<0 or r>8:return None
    F,Q,raw=boundary(f,node)
    W,kind=discover(F,n,cap)
    if W is None:return None
    z=quadratic_fourier(F,Q,n,W,limit)
    if z is None:return None
    values,_,_=z;decode=decoder(raw)
    out={s:(w,decode(s)) for s,w in enumerate(values) if w}
    return out,(n,r,n-len(W),kind,1<<(r+n-len(W)))

def truth(rep,m):
    return m in rep if isinstance(rep,frozenset) else rep&m==m

def virtual_merge(f,node,A,B,stats,state_cap,pair_cap):
    """Every cross-output bilinear form factors through both child signatures.
    A change in a formal feature vector in the kernel leaves every outside
    coefficient zero; thus replacing an actual assignment by any preimage
    leaves all parent coefficients and signs unchanged."""
    count=len(A)*len(B)
    if stats.pairs+count>pair_cap:stats.reason='pair cap';raise Capped
    stats.pairs+=count
    L,R,bs,entries=compile_merge(f,node)
    def unary(terms,x):
        q=0
        for m,c in terms.items():
            if truth(x,m):q^=c
        return q
    right=[(w,unary(R,y),sum(1<<i for i,m in enumerate(bs) if truth(y,m))) for w,y in B.values()]
    out=defaultdict(int)
    for u,x in A.values():
        p=unary(L,x);masks=defaultdict(int)
        for a,rs in entries.items():
            if truth(x,a):
                for q,z in rs.items():masks[q]^=z
        forms=[(q,z) for q,z in masks.items() if z]
        for w,q,t in right:
            s=p^q
            for k,z in forms:
                if (z&t).bit_count()&1:s^=k
            out[s>>1]+=(-u*w if s&1 else u*w)
            if len(out)>state_cap:stats.reason='state cap (virtual)';raise Capped
    _,_,raw=boundary(f,node);decode=decoder(raw)
    return {s:(w,decode(s)) for s,w in out.items() if w}

def hybrid(f,root,limit=512,state_cap=40000,pair_cap=2500000,truncate=None):
    """Exact shortcuts, optional safe L1 tail tracking as in R16.
    Try one local shortcut per eligible node, otherwise recurse."""
    stats=Stats();used=[];attempts=0;drops=0
    def rec(t):
        nonlocal attempts,drops
        n=t.S.bit_count()
        z=None
        if t.left is not None and n>=8 and t.rank<=8:
            attempts+=1;z=local(f,t,limit)
        if z is not None:
            A,meta=z;used.append(meta);err=0
        elif t.left is None:
            A={}
            for x in (0,t.S) if t.S else (0,):
                key=sum(1<<i for i,c in enumerate(t.cols) if x and x|c in f)
                w=-1 if x and x in f else 1
                old,rep=A.get(key,(0,x));A[key]=(old+w,rep)
            A={i:z for i,z in A.items() if z[0]};err=0
        else:
            a,e,na=rec(t.left);b,h,nb=rec(t.right)
            err=min(e*min(1<<t.right.S.bit_count(),nb+h)+na*h,
                    h*min(1<<t.left.S.bit_count(),na+e)+nb*e)
            if any(isinstance(x,frozenset) for _,x in list(a.values())[:1]+list(b.values())[:1]):
                A=virtual_merge(f,t,a,b,stats,state_cap,pair_cap)
            else:A=merge(f,t,a,b,stats,state_cap,pair_cap)
        if truncate is not None and len(A)>truncate:
            ranked=sorted(A.items(),key=lambda item:(-abs(item[1][0]),item[0]))
            err+=sum(abs(w) for _,(w,_) in ranked[truncate:])
            drops+=len(A)-truncate;A=dict(ranked[:truncate])
        norm=sum(abs(w) for w,_ in A.values())
        stats.peak=max(stats.peak,len(A));stats.completed+=1
        return A,err,norm
    try:
        A,e,_=rec(root);g=A.get(0,(0,0))[0]
        if 0 in f:g=-g
        return g,e,stats,used,attempts,drops
    except Capped:return None,None,stats,used,attempts,drops

def brute_table(f,t):
    S=t.S;F,Q,_=boundary(f,t);n=S.bit_count();out=defaultdict(int)
    for a in range(1<<n):
        s=sum((sum(m&a==m for m in q)&1)<<i for i,q in enumerate(Q))
        out[s]+=1-2*(sum(m&a==m for m in F)&1)
    return {s:w for s,w in out.items() if w}

def tests():
    rng=Random(1801);checks=Counter()
    for n in range(4,11):
        v=(1<<n)-1;terms=[a for a in range(1<<n) if a.bit_count()<=3]
        for _ in range(30):
            f=frozenset(a for a in terms if rng.random()<.13)
            order=list(bitlist(v));rng.shuffle(order)
            t=build(f,order,'balanced')
            for node in (t,t.left,t.right):
                z=local(f,node,1024,min_size=0)
                if z is not None:
                    A,_=z;assert {s:w for s,(w,_) in A.items()}==brute_table(f,node)
                    checks['Fourier interface']+=1
            # Directly test formal merges on every small random example.
            A=brute_table(f,t.left);B=brute_table(f,t.right)
            da=decoder(boundary(f,t.left)[2]);db=decoder(boundary(f,t.right)[2])
            Z=virtual_merge(f,t,{s:(w,da(s)) for s,w in A.items()},
                   {s:(w,db(s)) for s,w in B.items()},Stats(),100000,1000000)
            assert {s:w for s,(w,_) in Z.items()}==brute_table(f,t)
            checks['formal merge']+=1
            for k in (None,2,8):
                g,e,*_=hybrid(f,t,truncate=k)
                assert abs(g-gap(f,v))<=e
                checks['hybrid interval']+=1
    for n in range(4,10):
        v=(1<<n)-1;terms=[a for a in range(1<<n) if a.bit_count()<=3]
        for _ in range(20):
            f=frozenset(a for a in terms if rng.random()<.2)
            target=gap(f,v)
            for k in (0,2,4):
                lo,hi,*_=refined_interval(f,v,4,k)
                assert lo<=target<=hi
                checks['refined interval']+=1
    print('PASS',dict(checks),flush=True)

def clustered_tree(f,v):
    """Infer connected components from cubic support alone; quadratic edges
    remain in boundary signatures. No labels from the generator."""
    groups=[]
    for m in sorted(f):
        if m.bit_count()!=3:continue
        touched=[g for g in groups if g&m]
        for g in touched:groups.remove(g);m|=g
        groups.append(m)
    used=0
    for g in groups:used|=g
    groups+=list(bitlist(v&~used))
    nodes=[build(f,list(bitlist(g)),'balanced') for g in sorted(groups)]
    while len(nodes)>1:
        nodes=[parent(f,nodes[i],nodes[i+1]) if i+1<len(nodes) else nodes[i]
               for i in range(0,len(nodes),2)]
    return nodes[0]

def block_family(n,b,seed=1802):
    rng=Random(seed);f=set();parities=[]
    for j in range(b):
        F,_=planted(n,2,seed+j)
        f.symmetric_difference_update(m<<(j*n) for m in F if m)
        P=[1<<(j*n+i) for i in range(n) if rng.getrandbits(1)]
        parities.append(P)
        if j:
            for x in P:
                for y in parities[j-1]:f.symmetric_difference_update({x|y})
    return frozenset(f),(1<<(n*b))-1

def block_oracle(f,n,b):
    """Independent exact transfer via per-block exhaustive enumeration, only n<=20."""
    S=(1<<n)-1;tables=[]
    for j in range(b):
        T=S<<(j*n)
        a=Node(T,pivots(f,T))
        tables.append(brute_table(f,a))
    nodes=[Node(S<<(j*n),pivots(f,S<<(j*n))) for j in range(b)]
    decode=[decoder(boundary(f,t)[2]) for t in nodes]
    tabs=[{s:(w,d(s)) for s,w in z.items()} for d,z in zip(decode,tables)]
    A=tabs[0];t=nodes[0]
    for B,u in zip(tabs[1:],nodes[1:]):
        t=parent(f,t,u);A=virtual_merge(f,t,A,B,Stats(),100000,1000000)
    return A.get(0,(0,0))[0]

def benches():
    for n,b in ((12,4),(16,4),(20,4),(24,4),(24,8),(32,8)):
        f,v=block_family(n,b);t=clustered_tree(f,v)
        start=perf_counter();g,e,st,used,tries,drops=hybrid(f,t,limit=512)
        sec=perf_counter()-start
        assert g is not None and e==0
        if n<=16:assert g==block_oracle(f,n,b)
        start=perf_counter();old,ss=evaluate(f,t,state_cap=40000,pair_cap=2500000)
        if old is not None:assert old==g
        print('BLOCK',n,b,'N',v.bit_count(),'terms',len(f),'gap',g,'hybrid sec',round(sec,3),
              'pairs',st.pairs,'peak',st.peak,'shortcuts',used,'tries',tries,
              'baseline',ss.reason,'pairs',ss.pairs,'peak',ss.peak,'sec',round(perf_counter()-start,3),flush=True)
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(10,110,1402),(14,170,1404)):
        g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        p=reference(g,n)[0];f,v,den=checkpoint(g,n);root,_=ordered_tree(f,list(bitlist(v)))
        F,V,s,t,_,_,_=search(f,v,list(bitlist(v)),steps=2,initial=root);den/=Fraction(2)**s
        expected=(1-2*p)*den
        start=perf_counter();g0,ss=evaluate(F,t,state_cap=40000,pair_cap=2500000)
        base=perf_counter()-start
        for cap in (None,128):
            start=perf_counter();a,e,st,used,tries,drop=hybrid(F,t,limit=512,truncate=cap)
            if a is not None:
                assert abs(a-expected)<=e
                verdict,lo,hi=outcome(a,e,den);assert lo<=p<=hi
            else:verdict='?';lo,hi=0,1
            print('CIRCUIT',seed,'N',V.bit_count(),'cap',cap,'pairs',st.pairs,'peak',st.peak,
                  'blocks',used,'tries',tries,'drops',drop,'decision',verdict,'interval',(float(lo),float(hi)),
                  'reason',st.reason,'sec',round(perf_counter()-start,3),
                  'baseline',ss.reason,ss.pairs,round(base,3),flush=True)

def refined_interval(f,v,budget=64,block_cap=0,macro=8):
    """Extend R16 best-first refinement: solve low-codimension cubic
    leaves exactly instead of branching them. Track interval widths after
    each fixed-size macro to test whether geometric convergence occurs.
    """
    from heapq import heappush,heappop
    from cancellation_geometry_v9 import transform
    from cancellation_geometry_v16 import correlation_bound,chosen_directions,quadratic_gap
    from bqp_experiment_v5 import substitute
    queue=[];counter=0;known=0;radius=0;blocks=0;gauss=0
    def push(f,v,scale):
        nonlocal counter,known,radius,blocks,gauss
        F,V,s,_,_=transform(f,v,'axis');scale*=1<<s
        if max(map(int.bit_count,F),default=0)<=2:
            known+=scale*quadratic_gap(F,V);return
        if block_cap:
            n=V.bit_count()
            # Cheap coordinate cover first; only small cubic leaves qualify
            # for rotated recovery, to avoid spending on huge roots.
            if n<=40:
                t=Node(V,())
                z=local(F,t,1<<block_cap,min_size=0)
                if z is not None:
                    tab,meta=z;known+=(-1 if 0 in F else 1)*scale*tab.get(0,(0,0))[0]
                    blocks+=1;gauss+=meta[-1];return
        b=scale*correlation_bound(F,V,chosen_directions(F,V,2))
        if b:
            counter+=1;radius+=b;heappush(queue,(-b,counter,F,V,scale))
    push(f,v,1);steps=0;lo=known-radius;hi=known+radius;trace=[hi-lo]
    while queue and steps<budget and lo<=0<=hi:
        neg,_,F,V,scale=heappop(queue);radius+=neg
        x=chosen_directions(F,V,1)[0]
        push(frozenset(m for m in F if not m&x),V^x,scale)
        push(substitute(F,x,{0}),V^x,scale)
        steps+=1;lo=max(lo,known-radius);hi=min(hi,known+radius)
        assert lo<=hi
        if steps%macro==0:trace.append(hi-lo)
    if steps%macro:trace.append(hi-lo)
    return lo,hi,steps,len(queue),blocks,gauss,trace

def refinement_bench():
    from cancellation_geometry_v8 import stress
    from math import log2
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(10,110,1612),(12,140,1613)):
        if seed>=1612:
            g=[('H',q) for q in range(n)]+random_circuit(n,d,Random(seed))
            g += [('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
            out=n+3
        else:
            g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
            out=n
        p=reference(g,out)[0];f,v,den=checkpoint(g,out);root,_=ordered_tree(f,list(bitlist(v)))
        F,V,s,t,_,_,_=search(f,v,list(bitlist(v)),steps=2,initial=root);den/=Fraction(2)**s
        target=(1-2*p)*den
        for k in (0,3,5):
            start=perf_counter();lo,hi,steps,queued,blocks,gauss,trace=refined_interval(F,V,64,k)
            assert lo<=target<=hi
            verdict,pl,ph=outcome(Fraction(lo+hi,2),Fraction(hi-lo,2),den)
            bits=[round(log2(float(Fraction(x,den))),2) if x else '-inf' for x in trace]
            halves=sum(2*b<=a for a,b in zip(trace,trace[1:]))
            print('REFINE',seed,'k',k,'steps',steps,'queue',queued,'blocks',blocks,'gauss',gauss,
                  'interval',(float(pl),float(ph)),'decision',verdict,'macro log2 width',bits,
                  'halved',halves,'of',len(trace)-1,'sec',round(perf_counter()-start,3),flush=True)

if __name__=='__main__':
    import sys
    if 'test' in sys.argv:tests()
    if 'bench' in sys.argv:benches()
    if 'refine' in sys.argv:refinement_bench()
