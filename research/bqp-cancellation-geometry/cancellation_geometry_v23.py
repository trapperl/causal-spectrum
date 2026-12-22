"""R23: collective nonlinear shears of Boolean cubic phases.

For F=H+xD, every x -> x+g(other variables) is an involution.
Find quadratic g by binary elimination, imposing cancellation of ALL
quartic terms simultaneously. No gap oracle and no degree explosion.
"""
from itertools import combinations
from collections import Counter
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist
from cancellation_geometry_v9 import gap, mul, shear, best_shear
from cancellation_geometry_v16 import quadratic_gap
from cancellation_geometry_v21 import radical, reduce_sector
from cancellation_geometry_v20 import solve

def degree(F,d):
    return frozenset(m for m in F if m.bit_count()==d)

def derivative_rank(D):
    rows=Counter()
    for m in degree(D,2):
        a,b=bitlist(m);rows[a]^=b;rows[b]^=a
    B={}
    for a in rows.values():
        while a:
            p=a.bit_length()-1
            if p in B:a^=B[p]
            else:B[p]=a;break
    return len(B)

def legal_moves(D,V,quadratic=True,rank_gate=True):
    """Column elimination on quartic coefficients; return (delta,g)
    spanning every degree-preserving shear image of degree <=2.
    Track witnesses exactly. Sparse bitmask monomials avoid dense tensors.
    """
    # For quadratic rank >=6 the kernel of exterior multiplication
    # by the quadratic top form on degree 2 is exactly its own span.
    # Therefore g differs from 0 or D by an affine polynomial, and
    # D*D=D in the Boolean ring. No new shear images are possible.
    if rank_gate and derivative_rank(D)>=6:quadratic=False
    bits=list(bitlist(V))
    monomials=[0]+bits
    if quadratic:monomials += [a|b for a,b in combinations(bits,2)]
    B={}; out=[]
    for m in monomials:
        g=frozenset({m});delta=mul(D,g)
        q=degree(delta,4)
        while q:
            p=max(q)
            if p not in B:
                B[p]=(q,delta,g);break
            a,b,c=B[p];q^=a;delta^=b;g^=c
        else:
            if delta:out.append((delta,g))
    return out

def projected_basis(moves, projection):
    B={}
    for delta,g in moves:
        q=projection(delta)
        while q:
            p=max(q)
            if p not in B:
                B[p]=(q,delta,g);break
            a,b,c=B[p];q^=a;delta^=b;g^=c
    return B

def reduce_projection(F,B,projection):
    """Lexicographic normal form modulo the linear space of legal moves."""
    q=projection(F);G=F;w=frozenset()
    for p,(a,b,c) in sorted(B.items(),reverse=True):
        if p in q:q^=a;G^=b;w^=c
    return G,w,q

def candidates(F,V,x,kind):
    D=frozenset(m^x for m in F if m&x)
    if not D:return
    if kind=='single':
        bits=list(bitlist(V^x))
        moves=[(mul(D,{m}),frozenset({m})) for m in bits+[a|b for a,b in combinations(bits,2)]]
        for delta,g in moves:
            if not degree(delta,4):yield F^delta,g
        return
    moves=legal_moves(D,V^x,kind=='collective')
    # Whole cubic normal form, plus target-specific normal forms.
    targets=[0]+[y for y in bitlist(V^x) if not any(m&y for m in degree(D,2))]
    for y in targets:
        def projection(S):
            return frozenset(m for m in S if m.bit_count()==3 and (not y or m&y))
        B=projected_basis(moves,projection)
        G,g,_=reduce_projection(F,B,projection)
        if g:yield G,g
    # Single basis moves can also improve structure without normal-form reduction.
    for d,g in moves:
        if len(d)>1 and len(d&F)*2>len(d):yield F^d,g

def score(F,V):
    return (-len(radical(F,V)),len(degree(F,3)),len(F))

def optimize(F,V,kind='collective',steps=8,pivot_cap=16):
    history=[];start=perf_counter()
    for _ in range(steps):
        base=score(F,V);best=base;choice=None
        counts=Counter(x for m in F for x in bitlist(m))
        # Prefer sparse derivatives: cheaper elimination and more legal moves.
        pivots=sorted(bitlist(V),key=lambda x:(counts[x],x))[:pivot_cap]
        for x in pivots:
            for G,g in candidates(F,V,x,kind):
                if G==F:continue
                s=score(G,V)
                if s<best:best=s;choice=G,x,g
        if choice is None:break
        G,x,g=choice
        assert G==shear(F,x,g) and not degree(G,4)
        history.append((x,g,base,best));F=G
    return F,history,perf_counter()-start

def tests():
    rng=Random(2302);counts=Counter()
    for n in range(3,9):
        V=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(24):
            F=frozenset(m for m in terms if rng.random()<.2)
            x=rng.choice(list(bitlist(V)));D=frozenset(m^x for m in F if m&x)
            truth=gap(F,V)
            for d,g in legal_moves(D,V^x):
                assert d==mul(D,g) and not degree(d,4)
                assert gap(F^d,V)==truth
                counts['legal witnesses']+=1
            for kind in ('affine','single','collective'):
                G,history,_=optimize(F,V,kind,steps=2)
                assert gap(G,V)==truth
                counts[kind]+=1
    print('PASS',dict(counts),flush=True)

def span_rank(S):
    B={}
    for a in S:
        a=frozenset(a)
        while a:
            p=max(a)
            if p in B:a^=B[p]
            else:B[p]=a;break
    return len(B)

def probe():
    rng=Random(2303)
    for n in (5,6,8,10,12):
        V=(1<<n)-1;bits=list(bitlist(V))
        pairs=[a|b for a,b in combinations(bits,2)]
        growth=Counter();example=None
        for _ in range(120):
            D=frozenset(m for m in pairs+bits if rng.random()<.25)
            affine=legal_moves(D,V,False)
            single=[(mul(D,{m}),{m}) for m in pairs]
            single=[(d,g) for d,g in single if not degree(d,4)]
            allmoves=legal_moves(D,V,rank_gate=False)
            if derivative_rank(D)>=6:
                assert span_rank(d for d,g in affine)==span_rank(d for d,g in allmoves)
                growth['rank>=6 verified']+=1
            r=span_rank(degree(d,3) for d,g in affine)
            s=span_rank(degree(d,3) for d,g in affine+single)
            t=span_rank(degree(d,3) for d,g in allmoves)
            growth[(s-r,t-s)]+=1
            if t>s and example is None:example=(sorted(D),r,s,t)
        print('SPAN',n,dict(growth),'example',example,flush=True)


def witness(D,V):
    bits=list(bitlist(V))
    base=legal_moves(D,V,False)
    for a,b in combinations(bits,2):
        d=mul(D,{a|b})
        if not degree(d,4):base.append((d,{a|b}))
    B=projected_basis(base,lambda d:degree(d,3))
    for d,g in legal_moves(D,V):
        _,_,r=reduce_projection(d,B,lambda d:degree(d,3))
        if r:yield d,g

def family(k,seed):
    """Connected planted family: locally nonlinear twists with quadratic
    cross-block edges. Generator is not supplied to optimizer."""
    rng=Random(seed);D0=frozenset([4,5,6,9,12,16,17,18,20,24])
    w=list(witness(D0,31));F=H=frozenset()
    for j in range(k):
        s=6*j;D=frozenset(m<<s for m in D0);x=32<<s
        base=frozenset(m|x for m in D)
        H^=base;F^=base
        delta,g=rng.choice(w);F^=frozenset(m<<s for m in delta)
        # Cross-block quadratic coupling, excluding shear pivot.
        if j:
            edge=(1<<(s+rng.randrange(5)))|(1<<(s-6+rng.randrange(5)))
            H^={edge};F^={edge}
    return F,H,(1<<(6*k))-1

def compare(F,V,steps=8,pivot_cap=16,budget=32):
    for kind in ('original','affine','single','collective'):
        if kind=='original':G,h,t=F,[],0
        else:G,h,t=optimize(F,V,kind,steps,pivot_cap)
        R,W,s,st=reduce_sector(G,V)
        t0=perf_counter()
        if not s:lo=hi=work=0
        else:
            a,b,work,_,_,_=solve(R,W,budget,'shift',5,1,False)
            lo,hi=s*a,s*b
        yield kind,G,h,t,R,W,s,lo,hi,work,perf_counter()-t0

def bench():
    for k in (1,2,3,4,6):
        F,H,V=family(k,23040+k)
        print('FAMILY',k,'n',V.bit_count(),'start',score(F,V),'unhidden',score(H,V),flush=True)
        truth=gap(F,V) if k<=2 else None
        if truth is not None:assert truth==gap(H,V)
        results=[]
        for kind,G,h,t,R,W,s,lo,hi,work,dt in compare(F,V,steps=2*k,pivot_cap=min(24,6*k)):
            if truth is not None:assert lo<=truth<=hi
            print(' ',kind,'shape',score(G,V),'residual',W.bit_count(),'moves',len(h),
                  'nonlinear',sum(any(m.bit_count()==2 for m in g) for _,g,_,_ in h),'work',work,
                  'exact',lo==hi,'gap',lo if lo==hi else None,
                  'radius',(hi-lo)//2,'prep',round(t,4),'solve',round(dt,4),flush=True)
            results.append((lo,hi))
        assert max(a for a,b in results)<=min(b for a,b in results)

def dense():
    rng=Random(2305)
    for n in (12,16,20,24):
        V=(1<<n)-1;bits=list(bitlist(V))
        F=frozenset(a|b|c for a,b,c in combinations(bits,3) if rng.random()<.5)
        print('DENSE',n,'start',score(F,V),flush=True)
        for kind in ('affine','single','collective'):
            G,h,t=optimize(F,V,kind,steps=2,pivot_cap=8)
            print(' ',kind,score(G,V),'moves',len(h),'time',round(t,4),flush=True)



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
        ranks=Counter(derivative_rank(frozenset(m^x for m in F if m&x)) for x in bitlist(V))
        print('CIRCUIT',seed,'n',N,'ranks',dict(ranks),'start',score(F,V),flush=True)
        for kind in ('original','affine','collective'):
            if kind=='original':G,h,t=F,[],0
            else:G,h,t=optimize(F,V,kind,steps=3,pivot_cap=8)
            R,W,s,st=reduce_sector(G,V)
            start=perf_counter()
            if not s:lo=hi=work=0
            else:
                lo,hi,work,*_=solve(R,W,64,'shift',5,1,False);lo*=s;hi*=s
            assert lo<=truth<=hi
            dec,pl,ph=outcome(Fraction(lo+hi,2),Fraction(hi-lo,2),den)
            print(' ',kind,'shape',score(G,V),'left',W.bit_count(),'moves',len(h),
                  'nonlinear',sum(any(m.bit_count()==2 for m in g) for _,g,_,_ in h),
                  'work',work,'exact',lo==hi,'interval',float(pl),float(ph),
                  'prep',round(t,3),'solve',round(perf_counter()-start,3),flush=True)


def joint_moves(Ds,V):
    """F=H+sum x_i D_i, all x_i absent from every D_j.
    Simultaneous x_i += g_i is an involution; eliminate quartics jointly.
    Witness monomials indexed by (pivot index, monomial).
    """
    bits=list(bitlist(V));B={};out=[]
    for i,D in enumerate(Ds):
        for m in [0]+bits+[a|b for a,b in combinations(bits,2)]:
            g=frozenset({(i,m)});delta=mul(D,{m});q=degree(delta,4)
            while q:
                p=max(q)
                if p not in B:B[p]=(q,delta,g);break
                a,b,c=B[p];q^=a;delta^=b;g^=c
            else:
                if delta:out.append((delta,g))
    return out

def joint_probe():
    rng=Random(2306);example=None
    for n in (6,7,8,9,10,12):
        V=(1<<n)-1;bits=list(bitlist(V));pairs=[a|b for a,b in combinations(bits,2)]
        count=Counter()
        for _ in range(120):
            Ds=[frozenset(m for m in pairs+bits if rng.random()<.5) for _ in range(2)]
            if min(derivative_rank(D) for D in Ds+[Ds[0]^Ds[1]])<6:continue
            count['high rank pencil']+=1
            base=[(d,frozenset((i,m) for m in g)) for i,D in enumerate(Ds) for d,g in legal_moves(D,V,False)]
            allmoves=joint_moves(Ds,V)
            r=span_rank(degree(d,3) for d,g in base)
            t=span_rank(degree(d,3) for d,g in allmoves)
            count[t-r]+=1
            for d,g in allmoves:
                assert not degree(d,4)
                dd=frozenset()
                for i,D in enumerate(Ds):dd^=mul(D,{m for j,m in g if i==j})
                assert dd==d
            if t>r and example is None:
                B=projected_basis(base,lambda d:degree(d,3))
                d,g=next((d,g) for d,g in allmoves if reduce_projection(d,B,lambda d:degree(d,3))[2])
                F=frozenset(m|(1<<(n+i)) for i,D in enumerate(Ds) for m in D)
                G=F^d;W=(1<<(n+2))-1
                assert gap(F,W)==gap(G,W)
                example=(n,Ds,d,g,r,t,gap(F,W))
                print('JOINT WITNESS',example,flush=True)
        print('JOINT SPAN',n,dict(count),flush=True)

if __name__=='__main__':
    import sys
    globals()[sys.argv[1]]()
