"""R25: coordinate-free constraint windows.

Directional derivatives of cubic phases are quadratic. Their essential
covector space is the annihilator of their translation stabilizer.
An independent pair of directions with small joint essential dimension
can be exposed as a local R24 window by an invertible linear chart.
"""
from itertools import combinations
from collections import Counter, defaultdict
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist, binary_kernel, substitute
from cancellation_geometry_v9 import gap
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import packed_tensor, contract, matrix_rank, rows, insert
from cancellation_geometry_v21 import echelon, reduce_sector
from cancellation_geometry_v24 import (monomials, value, support, assignments, derivatives,
    windows, propagate_batch, chain, window_score, local_relations)
from cancellation_geometry_v6 import factor_width, exact_from_residues
from cancellation_geometry_v20 import solve

def essential(D,V):
    """Minimum linear covector span through which quadratic D factors.
    Quadratic polar row space plus at most one covector for the linear
    character on its radical, including the Boolean square corrections.
    """
    rr=defaultdict(int)
    for m in D:
        if m.bit_count()==2:
            a,b=bitlist(m);rr[a]^=b;rr[b]^=a
    B=echelon(rr.values());K=list(binary_kernel(B.values(),V))
    # K is a basis of the radical, and D(w)+D(0) is linear on it.
    good=[w for w in K if value(D,w)^value(D,0)]
    if good:
        # Kernel basis has unique nonpivot coordinates in standard RREF.
        free=V^sum(B);L=0
        for w in good:
            p=w&free;assert p.bit_count()==1;L^=p
        B=echelon(list(B.values())+[L])
    return tuple(B.values())

def invariant(L,a):
    return not (L&a).bit_count()%2

def chart(F,V,P,S):
    """Expose pivot direction span P and local covector space S.
    S annihilates P. Do two RREF-based invertible triangular substitutions.
    The selected pivots can change basis within P.
    """
    B=echelon(P);piv=sum(B)
    assert all(invariant(L,a) for a in B.values() for L in S)
    for x in bitlist(V^piv):
        r={x}|{p for p,a in B.items() if a&x}
        if len(r)>1:F=substitute(F,x,r)
    # After pivot chart, covectors contain no pivot coordinates.
    C=echelon(L&~piv for L in S);U=sum(C)
    for p,L in C.items():
        if L!=p:F=substitute(F,p,set(bitlist(L)))
    return F,piv,U

def find(F,V,cap=6,probe_weight=2,direction_cap=128,pair_cap=32,extra=()):
    n=V.bit_count();assert V==(1<<n)-1
    M=packed_tensor(F,n);Q=[];calls=0
    bits=list(bitlist(V))
    probes=set(extra)
    for weight in range(1,probe_weight+1):
        probes.update(sum(aa) for aa in combinations(bits,weight))
    for a in sorted(probes):
        calls+=1
        r=matrix_rank(contract(M,a),n,cap)
        if r>cap:continue
        D=derivative(F,a);S=essential(D,V)
        if 0<len(S)<=cap and all(invariant(L,a) for L in S):
            Q.append((a,D,S,r))
    # Prefer high-rank derivatives: nontrivial joint constraints rather than
    # the large number of weak single directions in sparse phases.
    Q.sort(key=lambda q:(-q[3],len(q[2]),q[0].bit_count(),q[0]))
    Q=Q[:direction_cap];pairs=[]
    for i,(a,D,S,r) in enumerate(Q):
        for b,E,T,s in Q[i+1:]:
            if not all(invariant(L,b) for L in S):continue
            if not all(invariant(L,a) for L in T):continue
            U=tuple(echelon(S+T).values())
            if len(U)>cap or len(U)==len(S)+len(T):continue
            # These exact checks include the full quadratic and linear phase.
            assert not derivative(D,b) and not derivative(E,a)
            pairs.append(((-min(r,s),len(U),-(a.bit_count()+b.bit_count()),a,b),(a,b),U))
    pairs.sort()
    singles=[((a,),S) for a,D,S,r in Q]
    return [(P,S) for _,P,S in pairs[:pair_cap]]+singles[:min(8,pair_cap)],calls,len(Q),len(pairs)

def window_batch(F,V,piv,U):
    """One exact R24 batch from a SPECIFIED chart, not a fresh global scan."""
    D=derivatives(F,V);Ds=[D.get(x,frozenset()) for x in bitlist(piv)]
    assert all(not support(d)&~U for d in Ds)
    A=[a for a in assignments(U) if not any(value(d,a) for d in Ds)]
    if not A:return frozenset({1}),1,0
    R=frozenset();targets=0
    for x,d in D.items():
        if x&(U|piv):continue
        q=frozenset(m for m in d if m and m&U==m)
        if not q:continue
        c=value(q,A[0])
        if any(value(q,a)!=c for a in A[1:]):continue
        R^=frozenset(m|x for m in q^({0} if c else set()));targets+=1
    return F^R,V,targets

def recover(F,V,cap=6,steps=12,probe_weight=2,pair_cap=24,direction_cap=128):
    """Batch coordinate windows first; if blocked, test intrinsic windows.
    Accept only a strict decrease in a public cost proxy in the new chart.
    Rank probes are bounded; no assertion of general hidden-window recovery.
    """
    start=perf_counter();hist=[];st=Counter()
    for _ in range(steps):
        H,W,h,s,t=propagate_batch(F,V,steps=steps,cap=cap,pair_cap=256)
        st['axis batches']+=len(h)
        if W!=V:return H,W,hist,st,perf_counter()-start
        F=H
        old=window_score(F,V,cap)
        C,calls,q,p=find(F,V,cap,probe_weight,direction_cap,pair_cap)
        st['rank probes']+=calls;st['pairs proposed']+=p
        best=None
        for P,S in C:
            G,piv,U=chart(F,V,P,S)
            if len(P)==2 and all(a.bit_count()==1 for a in P) and G==F:continue
            E,W,k=window_batch(G,V,piv,U);st['charts']+=1
            if W!=V:return E,W,hist,st,perf_counter()-start
            if not k:continue
            # Chart can simplify geometry itself; score only post-batch.
            new=window_score(E,V,cap)
            if new>=old:continue
            key=(new,-k,len(E),P)
            if best is None or key<best[0]:best=key,E,P,S,k
        if best is None:break
        _,F,P,S,k=best
        hist.append((P,S,k,old,window_score(F,V,cap)))
        st['hidden batches']+=1;st['hidden targets']+=k
    return F,V,hist,st,perf_counter()-start

def tests():
    rng=Random(2502);C=Counter()
    for n in range(3,9):
        V=(1<<n)-1;ts=list(monomials(V,3))
        for _ in range(24):
            F=frozenset(m for m in ts if rng.random()<.18);truth=gap(F,V)
            a=rng.randrange(1,1<<n);D=derivative(F,a);S=essential(D,V)
            K=list(binary_kernel(S,V))
            assert all(not derivative(D,w) for w in K)
            # independently compute full translation stabilizer on small cases
            assert sum(not derivative(D,w) for w in range(1<<n))==1<<len(K)
            G,p,U=chart(F,V,(a,),S)
            assert gap(G,V)==truth
            E,W,k=window_batch(G,V,p,U)
            assert gap(E,W)==truth;C['single']+=1
            for b in rng.sample(range(1,1<<n),min(8,(1<<n)-1)):
                if a==b or derivative(D,b):continue
                T=essential(derivative(F,b),V)
                G,p,U=chart(F,V,(a,b),S+T)
                assert gap(G,V)==truth
                E,W,k=window_batch(G,V,p,U);assert gap(E,W)==truth
                C['pair']+=1
    print('PASS',dict(C),flush=True)

def dense_links(k,seed):
    _,H,V,_,L=chain(k,seed)
    for U,xs,Ds,core,Q in L:H^=core
    F=H
    for j,(U,xs,Ds,core,Q) in enumerate(L):
        for prev in L[:j]:F^=frozenset(m|xs[0] for m in prev[4])
    return F,H,V,L

def scramble(F,V,L,kind,seed):
    """Mix pivot coordinates across neighboring blocks and optionally
    mix all six local neighbors. Return only phase; no inverse to solver."""
    rng=Random(seed)
    piv=[x for _,xs,_,_,_ in L for x in xs]
    if kind=='pivot':
        # Disjoint three-coordinate invertible changes, each hidden direction
        # has Hamming weight <=3, independent of total problem dimension.
        for i in range(0,len(piv)-2,3):
            a,b,c=piv[i:i+3]
            for x,y in ((a,b),(b,c),(c,a)):F=substitute(F,x,{x,y})
    elif kind=='cross':
        # Mix pivots across the first/second registers; local neighbor
        # coordinates hidden within blocks by random invertible changes.
        for i in range(0,len(piv)-1,2):
            a,b=piv[i:i+2];F=substitute(F,a,{a,b})
        for U,_,_,_,_ in L:
            bs=list(bitlist(U))
            for _ in range(8):
                a,b=rng.sample(bs,2);F=substitute(F,a,{a,b})
    elif kind=='dense':
        bits=list(bitlist(V))
        for _ in range(3*len(bits)):
            a,b=rng.sample(bits,2);F=substitute(F,a,{a,b})
    else:raise ValueError(kind)
    return F

def bench():
    for kind in ('pivot','cross','dense'):
        for k in (2,3,4,6):
            F,H,V,L=dense_links(k,25100+k);truth,_,_=exact_from_residues(H,V,max_width=16)
            F=scramble(F,V,L,kind,25000+k)
            if k==2:assert gap(F,V)==truth
            print('CASE',kind,k,'n',V.bit_count(),'start width',factor_width(F,V),'terms',len(F),flush=True)
            for label in ('axis','hidden'):
                if label=='axis':G,W,h,st,t=propagate_batch(F,V,steps=2*k,cap=6)
                else:G,W,h,st,t=recover(F,V,cap=6,steps=2*k,probe_weight=2,pair_cap=32)
                w=factor_width(G,W);a=None
                if w<=16:
                    a,_,_=exact_from_residues(G,W,max_width=16);assert a==truth
                print(' ',label,'width',w,'terms',len(G),'moves',len(h),'stats',dict(st),
                      'exact',a is not None,'time',round(t,4),flush=True)


def kernel_probe(F,V,cap=6,tries=128,kernel_cap=10,seed=2507,max_probes=100000):
    """Basis-independent random annihilator tests. For a direction a whose
    contraction has rank r, Pr[T(a,b,.)=0]=2^-r for uniform b.
    For a small joint window S, BOTH pivots lie in ker(T_b) when b annihilates S.
    Enumerate only kernels up to a fixed dimension; skip larger kernels.
    """
    n=V.bit_count();M=packed_tensor(F,n);rng=Random(seed)
    found=set();seen=set();st=Counter()
    for _ in range(tries):
        b=rng.randrange(1<<n)
        K=list(binary_kernel(rows(contract(M,b),n),V))
        st['kernel draws']+=1
        if len(K)>kernel_cap:st['skipped large']+=1;continue
        # Build vector+matrix spans by doubling, no repeated contractions.
        S=[(0,0)]
        for a in K:
            q=contract(M,a);S += [(x^a,y^q) for x,y in S]
        for a,q in S[1:]:
            if a in seen:continue
            seen.add(a);st['rank probes']+=1
            if matrix_rank(q,n,cap)<=cap:found.add(a)
            if st['rank probes']>=max_probes:break
        if st['rank probes']>=max_probes:break
    st['low rank']=len(found)
    return found,st

def kernel_recover(F,V,cap=6,steps=8,tries=128,kernel_cap=10,pair_cap=32):
    start=perf_counter();stats=Counter();h=[]
    for step in range(steps):
        G,W,history,st,t=recover(F,V,cap=cap,steps=1,probe_weight=2,pair_cap=pair_cap)
        stats.update(st)
        if W!=V:return G,W,h,stats,perf_counter()-start
        if G!=F:
            F=G;h+=history;continue
        found,st=kernel_probe(F,V,cap,tries,kernel_cap,25070+step);stats.update(st)
        C,calls,q,p=find(F,V,cap,0,256,pair_cap,found);stats['pairs kernel']+=p
        old=window_score(F,V,cap);best=None
        for P,S in C:
            G,piv,U=chart(F,V,P,S)
            E,W,k=window_batch(G,V,piv,U);stats['kernel charts']+=1
            if W!=V:return E,W,h,stats,perf_counter()-start
            if not k:continue
            new=window_score(E,V,cap)
            if new>=old:continue
            key=(new,-k,len(E),P)
            if best is None or key<best[0]:best=key,E,P,S,k
        if best is None:break
        _,F,P,S,k=best;h.append((P,S,k,old,window_score(F,V,cap)))
        stats['kernel batches']+=1;stats['kernel targets']+=k
    return F,V,h,stats,perf_counter()-start

def kernel_bench():
    for k in (2,3,4,6):
        F,H,V,L=dense_links(k,25100+k);truth,_,_=exact_from_residues(H,V,max_width=16)
        F=scramble(F,V,L,'dense',25000+k)
        start=perf_counter();found,stats=kernel_probe(F,V,6,192,12)
        C,calls,q,p=find(F,V,6,0,256,48,found)
        print('KERNEL',k,'n',V.bit_count(),dict(stats),'pairs',p,'probe',round(perf_counter()-start,4),flush=True)
        G,W,h,st,t=kernel_recover(F,V,cap=6,steps=2*k,tries=192,kernel_cap=12,pair_cap=48)
        w=factor_width(G,W);a=None
        if w<=16:
            a,_,_=exact_from_residues(G,W,max_width=16);assert a==truth
        print(' ',factor_width(F,V),'->',w,'terms',len(F),'->',len(G),'stats',dict(st),'exact',a is not None,'time',round(t,4),flush=True)


def quotient_window(F,V,piv,U):
    """Full coefficient-wise local ideal reduction, beyond constant detachment.
    In F=H+p.D, every monomial in outside variables has a local coefficient.
    Reduce each coefficient modulo the exact feasible-set relation space.
    Degree bounds depend on the outside monomial degree.
    """
    D=derivatives(F,V);Ds=[D.get(x,frozenset()) for x in bitlist(piv)]
    assert all(not support(d)&~U for d in Ds)
    rels,num=local_relations(Ds,U)
    if not num:return frozenset({1}),1,0
    # Relation pivots are greatest (degree, numeric label) monomials, because
    # R24 columns were processed by degree then index-combination order.
    # Explicit elimination here makes ordering independent of that detail.
    B={}
    key=lambda m:(m.bit_count(),m)
    for r in rels:
        while r:
            p=max(r,key=key)
            if p in B:r^=B[p]
            else:B[p]=r;break
    terms=defaultdict(set);out={m for m in F if m&piv}
    for m in F:
        if not m&piv:terms[m&~U].add(m&U)
    changes=0
    for x,q in terms.items():
        orig=frozenset(q);r=orig
        for p,g in sorted(B.items(),key=lambda z:key(z[0]),reverse=True):
            if p in r:r^=g
        score=lambda q:(sum(m.bit_count()==3-x.bit_count() for m in q),len(q))
        if score(r)>score(orig):r=orig
        assert all((m|x).bit_count()<=3 for m in r)
        changes+=r!=orig
        out.update(m|x for m in r)
    return frozenset(out),V,changes

def quotient_recover(F,V,cap=6,steps=8,tries=96,kernel_cap=12,pair_cap=32):
    start=perf_counter();hist=[];st=Counter()
    for step in range(steps):
        H,W,h,s,t=propagate_batch(F,V,steps=steps,cap=cap,pair_cap=256)
        st['axis batches']+=len(h)
        if W!=V:return H,W,hist,st,perf_counter()-start
        F=H;old=window_score(F,V,cap);best=None
        C,calls,q,p=find(F,V,cap,2,128,pair_cap);st['rank probes']+=calls
        for search in range(2 if tries else 1):
            if search:
                found,s=kernel_probe(F,V,cap,tries,kernel_cap,25190+step,60000);st.update(s)
                C,calls,q,p=find(F,V,cap,0,256,pair_cap,found)
            for P,S in C:
                G,piv,U=chart(F,V,P,S)
                E,W,k=quotient_window(G,V,piv,U);st['charts']+=1
                if W!=V:return E,W,hist,st,perf_counter()-start
                if not k:continue
                new=window_score(E,V,cap)
                if new>=old:continue
                key=(new,-k,len(E),P)
                if best is None or key<best[0]:best=key,E,P,S,k
            if best is not None:break
        if best is None:break
        _,F,P,S,k=best
        hist.append((P,S,k));st['quotient moves']+=1;st['coefficients']+=k
    return F,V,hist,st,perf_counter()-start

def quotient_tests():
    rng=Random(2512);C=Counter()
    for n in range(3,9):
        V=(1<<n)-1;ts=list(monomials(V,3))
        for _ in range(24):
            F=frozenset(m for m in ts if rng.random()<.18);truth=gap(F,V)
            C0,calls,q,p=find(F,V,min(6,n),2,32,8)
            for P,S in C0:
                G,piv,U=chart(F,V,P,S);E,W,k=quotient_window(G,V,piv,U)
                assert gap(E,W)==truth;C['quotient']+=1
    print('PASS',dict(C),flush=True)

def quotient_bench():
    for k in (2,3,4,6):
        F,H,V,L=dense_links(k,25100+k);truth,_,_=exact_from_residues(H,V,max_width=16)
        F=scramble(F,V,L,'dense',25000+k)
        G,W,h,st,t=quotient_recover(F,V,steps=2*k,tries=128,kernel_cap=12,pair_cap=32)
        w=factor_width(G,W);a=None
        if w<=16:
            a,_,_=exact_from_residues(G,W,max_width=16);assert a==truth
        print('QUOTIENT',k,'n',V.bit_count(),factor_width(F,V),'->',w,
              'terms',len(F),'->',len(G),'moves',len(h),'stats',dict(st),'exact',a is not None,
              'time',round(t,4),flush=True)

def circuits():
    from fractions import Fraction
    from bqp_experiment_v5 import random_circuit,reference
    from cancellation_geometry_v16 import checkpoint,outcome
    from cancellation_geometry_v17 import compact
    from cancellation_geometry_v13 import ordered_tree
    from cancellation_geometry_v15 import search
    for n,d,seed in ((8,75,912),(12,140,914),(10,110,1612),(12,140,1613),(10,110,1402)):
        if seed in (1612,1613):
            g=[('H',q) for q in range(n)]+random_circuit(n,d,Random(seed))
            g += [('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
            out=n+3
        else:
            g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
            out=n
        p=reference(g,out)[0];f,v,den=checkpoint(g,out);root,_=ordered_tree(f,list(bitlist(v)))
        F,V,s,t,*_=search(f,v,list(bitlist(v)),steps=2,initial=root);den/=Fraction(2)**s
        H,W,w,st=reduce_sector(F,V)
        if not w or not W:continue
        N=W.bit_count();F=compact(H,W);V=(1<<N)-1;den/=w;truth=(1-2*p)*den
        print('CIRCUIT',seed,'n',N,'width',factor_width(F,V),flush=True)
        for kind in ('axis','rotated','quotient'):
            if kind=='axis':G,W,h,st,t=propagate_batch(F,V,steps=4,cap=6)
            elif kind=='rotated':G,W,h,st,t=recover(F,V,cap=6,steps=3,pair_cap=16)
            else:G,W,h,st,t=quotient_recover(F,V,cap=6,steps=3,tries=0,pair_cap=16)
            R,Z,s,_=reduce_sector(G,W);start=perf_counter()
            if s:lo,hi,work,*_=solve(R,Z,64,'shift',5,1,False);lo*=s;hi*=s
            else:lo=hi=work=0
            assert lo<=truth<=hi
            dec,pl,ph=outcome(Fraction(lo+hi,2),Fraction(hi-lo,2),den)
            print(' ',kind,'width',factor_width(G,W),'left',Z.bit_count(),'stats',dict(st),
                  'work',work,'exact',lo==hi,'interval',float(pl),float(ph),
                  'prep',round(t,3),'solve',round(perf_counter()-start,3),flush=True)


def scaling():
    for k in (4,8,12,16):
        for seed in (25100+k,25200+k):
            F,H,V,L=dense_links(k,seed);truth,_,_=exact_from_residues(H,V,max_width=16)
            F=scramble(F,V,L,'pivot',seed+17)
            G,W,h,st,t=recover(F,V,cap=6,steps=2*k,probe_weight=2,pair_cap=32,direction_cap=128)
            w=factor_width(G,W);a=None;solve_t=None
            if w<=16:
                start=perf_counter();a,_,_=exact_from_residues(G,W,max_width=16);assert a==truth
                solve_t=perf_counter()-start
            print('SCALE',k,'seed',seed,'n',V.bit_count(),factor_width(F,V),'->',w,
                  'terms',len(F),'->',len(G),'stats',dict(st),'exact',a is not None,
                  'prep',round(t,4),'solve',round(solve_t,4) if solve_t is not None else None,flush=True)

def dense_control():
    rng=Random(2514)
    for n in (12,16,24,32):
        V=(1<<n)-1;F=frozenset(m for m in monomials(V,3) if m.bit_count()==3 and rng.random()<.5)
        G,W,h,st,t=quotient_recover(F,V,steps=2,tries=32,kernel_cap=10,pair_cap=16)
        print('RANDOM',n,'same',G==F,'moves',len(h),'stats',dict(st),'prep',round(t,4),flush=True)

if __name__=='__main__':
    import sys
    globals()[sys.argv[1]]()
