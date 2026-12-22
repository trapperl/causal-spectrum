"""R24: bounded local constraint ideals and propagating rewrites.

F=H+sum x_i D_i for independent pivots. Sum over pivots enforces D_i=0.
Any polynomial R vanishing on that feasible set may be XORed into H.
Find all degree<=3 relations locally by GF(2) evaluation matrix elimination.
A degree-d relation can be multiplied by outside monomials of degree<=3-d.
The rewrite is exact globally, without enumerating global assignments.
"""
from itertools import combinations
from collections import Counter, defaultdict
from random import Random
from time import perf_counter
from fractions import Fraction
from bqp_experiment_v5 import bitlist
from cancellation_geometry_v9 import gap, mul
from cancellation_geometry_v23 import degree, derivative_rank, legal_moves, joint_moves, projected_basis, reduce_projection, span_rank, score, optimize
from cancellation_geometry_v21 import radical, reduce_sector
from cancellation_geometry_v20 import solve

def support(F):
    s=0
    for m in F:s|=m
    return s

def monomials(V,d):
    for k in range(d+1):
        yield from (sum(c) for c in combinations(bitlist(V),k))

def assignments(V):
    a=V
    while True:
        yield a
        if not a:break
        a=(a-1)&V

def value(F,a):
    return sum((a&m)==m for m in F)&1

def local_relations(Ds,U,max_degree=3):
    """Kernel of evaluation at all local feasible points, ordered by degree.
    Every returned dependency is a true Boolean polynomial identity there.
    Complete for degree<=max_degree on U, including an empty feasible set.
    """
    assert all(not support(D)&~U for D in Ds)
    A=[a for a in assignments(U) if not any(value(D,a) for D in Ds)]
    B={};relations=[]
    for m in monomials(U,max_degree):
        e=sum(1<<i for i,a in enumerate(A) if a&m==m)
        r=frozenset({m})
        while e:
            p=e.bit_length()-1
            if p not in B:B[p]=e,r;break
            b,s=B[p];e^=b;r^=s
        else:relations.append(r)
    return relations,len(A)

def derivatives(F,V):
    D=defaultdict(set)
    for m in F:
        for x in bitlist(m):D[x].add(m^x)
    return {x:frozenset(D[x]) for x in bitlist(V) if D[x]}

def windows(F,V,cap=8,pair_cap=32,groups=2):
    D=derivatives(F,V);S={x:support(d) for x,d in D.items()}
    # Include singles and connected independent pairs; no hidden labels.
    W=[]
    for x,d in D.items():
        if S[x].bit_count()<=cap:W.append(((x,),S[x],(d,)))
    if groups>=2:
        for x,y in combinations(D,2):
            if (S[x]&y) or (S[y]&x) or not S[x]&S[y]:continue
            U=S[x]|S[y]
            if U.bit_count()<=cap:W.append(((x,y),U,(D[x],D[y])))
    # Prioritize larger groups and compact windows; deterministic cap.
    W.sort(key=lambda w:(-len(w[0]),w[1].bit_count(),w[0]))
    return W[:pair_cap]

def local_moves(F,V,pivots,U,Ds,kind):
    P=sum(pivots)
    if kind=='shear':
        if len(pivots)==1:
            moves=[d for d,g in legal_moves(Ds[0],U)]
        else:moves=[d for d,g in joint_moves(Ds,U)]
        return moves,None
    rels,feasible=local_relations(Ds,U)
    # A local relation times an outside monomial is still zero on D=0.
    # Only attach external factors which occur on some existing term
    # with matching local degree; this bounds the search and targets work.
    external=defaultdict(set)
    for m in F:
        if m&P or not m&U:continue
        a=m&U;b=m&~U
        if b:external[a].add(b)
    moves=list(rels)
    for r in rels:
        deg=max(map(int.bit_count,r),default=0)
        if deg>=3:continue
        factors={b for a in r for b in external[a] if b.bit_count()<=3-deg}
        for b in factors:moves.append(frozenset(m|b for m in r))
    assert all(not support(r)&P and not degree(r,4) for r in moves)
    return moves,feasible

def choices(F,V,pivots,U,Ds,kind):
    moves,feasible=local_moves(F,V,pivots,U,Ds,kind)
    if feasible==0:
        # No satisfying assignments; gap exactly zero.
        yield None,frozenset(),feasible
        return
    pairs=[(r,r) for r in moves]
    # Normal forms with different objectives, plus individually useful rows.
    affected=support(set().union(*moves)) if moves else 0
    targets=[0]+list(bitlist(affected))
    for y in targets:
        def project(S):
            return frozenset(m for m in S if m.bit_count()==3 and (not y or m&y))
        B=projected_basis(pairs,project)
        G,r,_=reduce_projection(F,B,project)
        if r:yield G,r,feasible
    for r in moves:
        if len(r&F)*2>len(r):yield F^r,r,feasible

def window_score(F,V,cap):
    D=derivatives(F,V)
    excess=sum(max(0,support(d).bit_count()-cap) for d in D.values())
    return (excess,)+score(F,V)

def rewrite(F,V,kind='ideal',steps=8,cap=8,pair_cap=32,objective='window'):
    history=[];stats=Counter();start=perf_counter()
    for _ in range(steps):
        metric=lambda G:window_score(G,V,cap) if objective=="window" else score(G,V)
        old=metric(F);best=old;which=None
        W=windows(F,V,cap,pair_cap);stats['windows']+=len(W)
        for pivots,U,Ds in W:
            for G,r,feasible in choices(F,V,pivots,U,Ds,kind):
                stats['candidates']+=1
                if G is None:
                    return frozenset({1}),1,history,stats,perf_counter()-start
                s=metric(G)
                if s<best:best=s;which=G,r,pivots,U,Ds
        if which is None:break
        G,r,pivots,U,Ds=which
        assert G==F^r and not support(r)&sum(pivots)
        # Verify relation on local points with arbitrary external factors:
        # partition into coefficients indexed by outside monomial.
        co=defaultdict(set)
        for m in r:co[m&~U].add(m&U)
        assert all(not any(value(q,a) for q in co.values())
                   for a in assignments(U) if not any(value(D,a) for D in Ds))
        history.append((pivots,U,r,old,best))
        stats['pair moves']+=len(pivots)>1
        stats['external moves']+=bool(support(r)&~U)
        F=G
    return F,V,history,stats,perf_counter()-start

def tests():
    rng=Random(2402);C=Counter()
    for n in range(3,10):
        V=(1<<n)-1;ts=list(monomials(V,3))
        for _ in range(20):
            F=frozenset(m for m in ts if rng.random()<.18);truth=gap(F,V)
            for pivots,U,Ds in windows(F,V,8,12):
                R,q=local_relations(Ds,U)
                for r in R:
                    assert gap(F^r,V)==truth;C['relations']+=1
                M,_=local_moves(F,V,pivots,U,Ds,'ideal')
                for r in M:
                    assert gap(F^r,V)==truth;C['extended']+=1
            for kind in ('ideal','shear'):
                G,W,h,s,t=rewrite(F,V,kind,2,8,12)
                assert gap(G,W)==truth;C[kind]+=1
    print('PASS',dict(C),flush=True)

def span_probe():
    rng=Random(2403)
    for n in (6,7,8,9,10):
        V=(1<<n)-1;T=list(monomials(V,2));stats=Counter();extra=[]
        for _ in range(40):
            Ds=[frozenset(m for m in T if rng.random()<.5) for _ in range(2)]
            if min(derivative_rank(D) for D in Ds+[Ds[0]^Ds[1]])<6:continue
            J=joint_moves(Ds,V);R,k=local_relations(Ds,V)
            j=span_rank(d for d,g in J);r=span_rank(R)
            assert span_rank(list(R)+[d for d,g in J])==r
            stats['cases']+=1;stats['strict']+=r>j;extra.append(r-j)
            stats['extra quadratic']+=span_rank(q for q in R if not degree(q,3))>span_rank(Ds)
        print('SPAN',n,dict(stats),'extra min/max',min(extra,default=0),max(extra,default=0),flush=True)


# A fixed high-rank pair found by the independent span probe; Q is an
# exact local relation not in the degree-preserving quadratic-shear image.
D0=(frozenset({32,33,4,5,6,36,8,9,10,12,17,18}),
    frozenset({0,1,32,3,4,36,6,8,40,10,16,48,24}))
Q0=frozenset({4,5})

def chain(k,seed):
    rng=Random(seed);F=H=frozenset();locals=[];edges=[]
    for j in range(k):
        shift=8*j;U=63<<shift;xs=(64<<shift,128<<shift)
        # Independently permute coordinates, preserving the constraint structure.
        b=list(bitlist(U));rng.shuffle(b)
        def remap(P):
            return frozenset(sum(b[i] for i in range(6) if m>>i&1) for m in P)
        Ds=tuple(remap(D) for D in D0);Q=remap(Q0)
        # Keep the base problem connected by a genuine quadratic link.
        core=frozenset(m for m in monomials(U,2) if rng.random()<.12)
        base=core^frozenset(m|x for x,D in zip(xs,Ds) for m in D)
        F^=base;H^=base
        if j:
            prior=locals[-1];edge=rng.choice(list(bitlist(prior[0])))|rng.choice(b)
            F^={edge};H^={edge};edges.append(edge)
            # On previous constraints, Q vanishes, so this hidden nonlinear
            # dependency does not change the answer but blocks next window.
            F^=frozenset(m|xs[0] for m in prior[4])
        locals.append((U,xs,Ds,core,Q))
    V=(1<<(8*k))-1
    # Independent reference: enumerate only feasible local assignments and
    # transfer signed weights along true quadratic links of clean chain.
    weights={}
    for j,(U,xs,Ds,core,Q) in enumerate(locals):
        A=[a for a in assignments(U) if not any(value(D,a) for D in Ds)]
        assert all(not value(Q,a) for a in A)
        out={}
        for a in A:
            z=4*(-1 if value(core,a) else 1)
            out[a]=z if not j else z*sum(w*(-1 if (a|b)&edges[j-1]==edges[j-1] else 1)
                                             for b,w in weights.items())
        weights=out
    return F,H,V,sum(weights.values()),locals

def chain_bench():
    for k in (1,2,3,4,6,8):
        F,H,V,truth,L=chain(k,24050+k)
        if k<=2:assert gap(F,V)==truth==gap(H,V)
        print('CHAIN',k,'n',V.bit_count(),'truth',truth,'start',window_score(F,V,6),
              'known',window_score(H,V,6),flush=True)
        for kind in ('original','R23','shear','ideal'):
            if kind=='original':G,W,h,st,t=F,V,[],{},0
            elif kind=='R23':G,h,t=optimize(F,V,'collective',steps=2*k,pivot_cap=8);W=V;st={}
            else:G,W,h,st,t=rewrite(F,V,kind,steps=3*k,cap=6,pair_cap=32)
            # Count generator windows made eligible, without exposing them to optimizer.
            D=derivatives(G,W)
            eligible=sum(all(x in D for x in xs) and
                         support(D[xs[0]]|D[xs[1]]).bit_count()<=6
                         for U,xs,Ds,core,Q in L)
            cleared=sum(not any(m&xs[0] and m&~(U|sum(xs)) for m in G) for U,xs,Ds,core,Q in L)
            R,Z,s,_=reduce_sector(G,W);start=perf_counter()
            if s:lo,hi,work,*_=solve(R,Z,64,'shift',5,1,False);lo*=s;hi*=s
            else:lo=hi=work=0
            assert lo<=truth<=hi
            print(' ',kind,'shape',window_score(G,W,6),'eligible',eligible,
                  'cleared',cleared,'left',Z.bit_count(),'work',work,'exact',lo==hi,
                  'moves',len(h),'external',st.get('external moves',0),'prep',round(t,4),
                  'solve',round(perf_counter()-start,4),flush=True)


def propagate(F,V,steps=32,cap=6,pair_cap=128):
    """Detach a neighboring derivative's local dependence when it is constant
    on feasible assignments. Each accepted move strictly removes terms
    containing both a selected outside pivot and the window's neighbors.
    No full ideal basis or expensive candidate scoring required.
    """
    start=perf_counter();history=[];st=Counter()
    for _ in range(steps):
        best=None;D=derivatives(F,V)
        W=windows(F,V,cap,pair_cap);st['windows']+=len(W)
        for pivots,U,Ds in W:
            A=[a for a in assignments(U) if not any(value(d,a) for d in Ds)]
            if not A:return frozenset({1}),1,history,st,perf_counter()-start
            for x,d in D.items():
                if x&(U|sum(pivots)):continue
                q=frozenset(m for m in d if m and m&U==m)
                if not q:continue
                c=value(q,A[0])
                if any(value(q,a)!=c for a in A[1:]):continue
                r=frozenset(m|x for m in (q^({0} if c else set())))
                G=F^r
                # Explicit derivative support decrease, not just term count.
                dn=d^q^({0} if c else set())
                gain=support(d).bit_count()-support(dn).bit_count()
                if gain<=0:continue
                old=window_score(F,V,cap);new=window_score(G,V,cap)
                if new>=old:continue
                key=(new,-gain,-len(pivots),pivots,x)
                if best is None or key<best[0]:best=key,G,pivots,U,r,x,old,new
        if best is None:break
        _,G,pivots,U,r,x,old,new=best
        history.append((pivots,U,r,x,old,new));st['external moves']+=1
        st['pair moves']+=len(pivots)>1
        F=G
    return F,V,history,st,perf_counter()-start

def propagation_bench():
    for k in (2,3,4,6,8,12,16):
        F,H,V,truth,L=chain(k,24050+k)
        start=perf_counter();G,W,h,st,t=propagate(F,V,steps=3*k)
        D=derivatives(G,W)
        eligible=sum(all(x in D for x in xs) and
                     support(D[xs[0]]|D[xs[1]]).bit_count()<=6
                     for U,xs,Ds,core,Q in L)
        # A directly traceable cascade: each new group becomes available
        # after an earlier exact rewrite.
        if k<=2:assert gap(G,W)==truth
        print('PROP',k,'n',V.bit_count(),'eligible',eligible,'moves',len(h),
              'source/target',[(tuple(x.bit_length()-1 for x in p),x.bit_length()-1)
                              for p,U,r,x,_,_ in h],
              'pair',st['pair moves'],'prep',round(t,4),flush=True)
        if k<=8:
            R,Z,s,_=reduce_sector(G,W);start=perf_counter()
            if s:lo,hi,work,*_=solve(R,Z,64,'shift',5,1,False);lo*=s;hi*=s
            else:lo=hi=work=0
            assert lo<=truth<=hi
            print(' solve','left',Z.bit_count(),'work',work,'exact',lo==hi,
                  'time',round(perf_counter()-start,4),flush=True)

def circuits():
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
        print('CIRCUIT',seed,'n',N,'start',window_score(F,V,8),flush=True)
        for kind in ('original','R23','propagate','shear','ideal'):
            if kind=='original':G,W,h,st,t=F,V,[],{},0
            elif kind=='R23':G,h,t=optimize(F,V,'collective',steps=3,pivot_cap=8);W=V;st={}
            elif kind=='propagate':G,W,h,st,t=propagate(F,V,steps=8,cap=8,pair_cap=128)
            else:G,W,h,st,t=rewrite(F,V,kind,steps=3,cap=8,pair_cap=16)
            if W!=V:assert G==frozenset({1}) and W==1
            R,Z,s,_=reduce_sector(G,W);start=perf_counter()
            if s:lo,hi,work,*_=solve(R,Z,64,'shift',5,1,False);lo*=s;hi*=s
            else:lo=hi=work=0
            assert lo<=truth<=hi
            dec,pl,ph=outcome(Fraction(lo+hi,2),Fraction(hi-lo,2),den)
            print(' ',kind,'score',window_score(G,W,8),'left',Z.bit_count(),
                  'moves',len(h),'external',st.get('external moves',0),
                  'work',work,'exact',lo==hi,'interval',float(pl),float(ph),
                  'prep',round(t,3),'solve',round(perf_counter()-start,3),flush=True)

def propagation_tests():
    rng=Random(2409);count=0
    for n in range(3,11):
        V=(1<<n)-1;ts=list(monomials(V,3))
        for _ in range(24):
            F=frozenset(m for m in ts if rng.random()<.14)
            G,W,h,st,t=propagate(F,V,steps=8,cap=6)
            assert gap(F,V)==gap(G,W);count+=1
    print('PASS propagation',count,flush=True)


def contraction_bench():
    from cancellation_geometry_v6 import factor_width,exact_from_residues
    for k in (2,4,8,12,16):
        F,H,V,truth,L=chain(k,24050+k);G,W,h,st,t=propagate(F,V,steps=3*k)
        for label,P in [('raw',F),('propagated',G)]:
            start=perf_counter();a,w,b=exact_from_residues(P,V,max_width=16);assert a==truth
            print('CHAIN CRT',k,label,'width',w,'solve',round(perf_counter()-start,4),'gap',a,flush=True)
    # Harder synthetic geometry: inject O(k^2) vanishing links into the
    # same connected, bounded-width core, instead of one per adjacent pair.
    for k in (4,8,12,16):
        _,H,V,_,L=chain(k,24100+k)
        # remove random local phases so the large examples have nonzero gaps
        for U,xs,Ds,core,Q in L:H^=core
        truth,_,_=exact_from_residues(H,V,max_width=16)
        F=H
        for j,(U,xs,Ds,core,Q) in enumerate(L):
            for past in L[:j]:F^=frozenset(m|xs[0] for m in past[4])
        rawwidth=factor_width(F,V)
        if k<=2:assert gap(F,V)==truth
        G,W,h,st,t=propagate(F,V,steps=k*k,cap=6,pair_cap=256)
        width=factor_width(G,W)
        print('DENSE LINKS',k,'n',V.bit_count(),'width',rawwidth,'->',width,
              'moves',len(h),'hidden terms',len(F^H),'restored',G==H,
              'prep',round(t,4),'gap',truth,flush=True)
        for name,P,w,VV in [('raw',F,rawwidth,V),('propagated',G,width,W)]:
            if w>16:
                print(' ',name,'skipped: width cap',flush=True);continue
            start=perf_counter();a,w,b=exact_from_residues(P,VV,max_width=16);assert a==truth
            print(' ',name,'exact',a,'time',round(perf_counter()-start,4),flush=True)

def dense_control():
    rng=Random(2408)
    for n in (12,16,24,32):
        V=(1<<n)-1;F=frozenset(m for m in monomials(V,3) if m.bit_count()==3 and rng.random()<.5)
        G,W,h,st,t=propagate(F,V,steps=8,cap=8)
        print('DENSE',n,'eligible',len(windows(F,V,8,128)),'moves',len(h),'same',G==F,'time',round(t,5),flush=True)


def propagate_batch(F,V,steps=32,cap=6,pair_cap=256):
    """All external constant coefficients from a single window are jointly
    removable: none touches the source pivots, so the proof remains valid.
    No recalculation of that feasible set between the individual deletions.
    """
    start=perf_counter();history=[];st=Counter()
    for _ in range(steps):
        D=derivatives(F,V);old=window_score(F,V,cap);best=None
        W=windows(F,V,cap,pair_cap);st['windows']+=len(W)
        for pivots,U,Ds in W:
            A=[a for a in assignments(U) if not any(value(d,a) for d in Ds)]
            if not A:return frozenset({1}),1,history,st,perf_counter()-start
            R=frozenset();targets=[]
            for x,d in D.items():
                if x&(U|sum(pivots)):continue
                q=frozenset(m for m in d if m and m&U==m)
                if not q:continue
                c=value(q,A[0])
                if any(value(q,a)!=c for a in A[1:]):continue
                dn=d^q^({0} if c else set())
                if support(dn).bit_count()>=support(d).bit_count():continue
                R^=frozenset(m|x for m in q^({0} if c else set()));targets.append(x)
            if not R:continue
            G=F^R;new=window_score(G,V,cap)
            if new>=old:continue
            key=(new,-len(targets),pivots)
            if best is None or key<best[0]:best=key,G,pivots,U,R,targets
        if best is None:break
        _,G,pivots,U,R,targets=best
        history.append((pivots,U,R,targets));st['external moves']+=len(targets)
        F=G
    return F,V,history,st,perf_counter()-start

def batch_bench():
    from cancellation_geometry_v6 import factor_width,exact_from_residues
    for k in (4,8,12,16,24,32):
        _,H,V,_,L=chain(k,24100+k)
        for U,xs,Ds,core,Q in L:H^=core
        truth,_,_=exact_from_residues(H,V,max_width=16)
        F=H
        for j,(U,xs,Ds,core,Q) in enumerate(L):
            for past in L[:j]:F^=frozenset(m|xs[0] for m in past[4])
        w=factor_width(F,V)
        G,W,h,st,t=propagate_batch(F,V,steps=2*k,cap=6,pair_cap=256)
        start=perf_counter();a,z,_=exact_from_residues(G,W,max_width=16);assert a==truth
        print('BATCH',k,'n',V.bit_count(),'width',w,'->',z,'rounds',len(h),
              'removed dependencies',st['external moves'],'restored',G==H,
              'prep',round(t,4),'solve',round(perf_counter()-start,4),'gap',a,flush=True)

def batch_tests():
    rng=Random(2411);count=0
    for n in range(3,11):
        V=(1<<n)-1;ts=list(monomials(V,3))
        for _ in range(24):
            F=frozenset(m for m in ts if rng.random()<.14)
            G,W,h,st,t=propagate_batch(F,V,steps=8,cap=6)
            assert gap(F,V)==gap(G,W);count+=1
    print('PASS batch',count,flush=True)

if __name__=='__main__':
    import sys
    globals()[sys.argv[1]]()
