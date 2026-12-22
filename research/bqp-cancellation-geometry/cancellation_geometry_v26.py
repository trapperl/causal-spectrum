"""R26: simultaneous constraint atlas and global multiplier register.

Find compatible essential covector spaces, verify the common annihilator
is an affine register, then extract local equations by GF(2) elimination.
The solver receives only the scrambled phase, not the planted atlas.
Bounded rank probes / search are heuristics; every accepted rewrite is exact.
"""
from collections import Counter, defaultdict
from itertools import combinations
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist, binary_kernel, substitute
from cancellation_geometry_v9 import gap
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import packed_tensor, contract, rows, matrix_rank, insert
from cancellation_geometry_v21 import echelon
from cancellation_geometry_v24 import assignments, monomials, value, support, local_relations
from cancellation_geometry_v25 import essential, dense_links, scramble, kernel_probe
from cancellation_geometry_v6 import factor_width, exact_from_residues

def parity(x): return x.bit_count() & 1

def complete_rows(groups,n):
    """Each given covector is a coordinate in a single invertible chart."""
    R=[]; B={}
    for S in groups:
        for s in S:
            if not insert(B,s):return None
            R.append(s)
    for i in range(n):
        a=1<<i
        if insert(B,a):R.append(a)
    assert len(R)==n
    return R

def apply_chart(F,R):
    """z=R*x. Row-reduce R, reversing operations for substitution."""
    R=list(R); n=len(R);ops=[]
    for i in range(n):
        j=next(j for j in range(i,n) if R[j]>>i&1)
        if j!=i:R[i],R[j]=R[j],R[i];ops.append(('swap',i,j))
        for j in range(n):
            if j!=i and R[j]>>i&1:R[j]^=R[i];ops.append(('add',j,i))
    assert R==[1<<i for i in range(n)]
    for kind,i,j in reversed(ops):
        a,b=1<<i,1<<j
        if kind=='add':F=substitute(F,a,{a,b})
        else:F=frozenset(m^(a|b) if bool(m&a)!=bool(m&b) else m for m in F)
    return F

def affine_register(F,M,V,S):
    """D_a D_b F=0 on all x for a,b in basis of ann(S).
    Cubic coefficient test plus constant finite-difference test."""
    n=V.bit_count(); K=list(binary_kernel(S,V))
    vals={a:value(F,a) for a in K}; c=value(F,0)
    for i,a in enumerate(K):
        rr=rows(contract(M,a),n)
        for b in K[i+1:]:
            u=0
            for x in bitlist(b):u^=rr[x.bit_length()-1]
            if u or (value(F,a^b)^vals[a]^vals[b]^c):return False
    return True

def candidates(F,V,tries=192,batches=1,seed=2601,cap=6,limit=100000):
    n=V.bit_count();bs=list(bitlist(V)); M=packed_tensor(F,n)
    found=set(bs);found.update(a|b for a,b in combinations(bs,2)); st=Counter()
    for i in range(batches):
        A,s=kernel_probe(F,V,cap,tries,12,seed+i,limit)
        found.update(A);st.update(s)
    if not batches:
        # Meet-in-the-middle low-rank filter: if a+b+c has rank <=cap and
        # a has rank <=cap, then b+c has rank <=2cap. This is a heuristic
        # filter, not an exhaustive weight-three scan.
        low=[a for a in bs if matrix_rank(contract(M,a),n,cap)<=cap]
        pairs=[a|b for a,b in combinations(bs,2)
               if matrix_rank(contract(M,a|b),n,2*cap)<=2*cap]
        found.update(a|b for a in low for b in pairs if not a&b)
    G=defaultdict(set)
    for a in sorted(found):
        if matrix_rank(contract(M,a),n,cap)!=cap:continue
        S=tuple(sorted(essential(derivative(F,a),V)))
        if len(S)==cap:G[S].add(a)
    st['groups']=len(G); st['distinct probes']=len(found)
    return G,st

def choose_atlas(F,V,G,cap=6,node_cap=200000,accept=None,check_cap=500):
    """Bounded clique/independent-subspace search. Verify global affineness
    BEFORE accepting the chart. Prefer larger register, not planted labels."""
    n=V.bit_count(); M=packed_tensor(F,n)
    S=sorted(G,key=lambda s:(-len(G[s]),s))
    A=[G[s] for s in S];N=len(S);adj=[set() for _ in S];st=Counter()
    for i,j in combinations(range(N),2):
        if any(parity(a&l) for a in A[i] for l in S[j]):continue
        if any(parity(a&l) for a in A[j] for l in S[i]):continue
        if len(echelon(S[i]+S[j]))!=2*cap:continue
        adj[i].add(j);adj[j].add(i)
    st['compatible pairs']=sum(map(len,adj))//2
    # Each selected space needs at least one independent annihilated
    # direction: for disjoint essential spaces these directions are independent.
    maxblocks=n//(cap+1)
    def dfs(chosen,remaining,B):
        st['search nodes']+=1
        if st['search nodes']>node_cap or st['register checks']>=check_cap:return None
        if len(chosen)==target:
            st['register checks']+=1
            if affine_register(F,M,V,tuple(B.values())):
                r=[S[i] for i in chosen]
                if accept is None or accept(r):return r
            return None
        if len(chosen)+len(remaining)<target:return None
        for j in sorted(remaining, key=lambda i:(-len(A[i]),-len(adj[i]&remaining),i)):
            remaining.remove(j)
            C=B.copy()
            if not all(insert(C,s) for s in S[j]):continue
            r=dfs(chosen+[j],remaining&adj[j],C)
            if r is not None:return r
            if st['search nodes']>=node_cap or st['register checks']>=check_cap:break
        return None
    targets=list(dict.fromkeys([n//(cap+2)]+list(range(maxblocks,0,-1))))
    for target in targets:
        if target<=0:continue
        r=dfs([],set(range(N)),{})
        if r is not None:
            st['blocks']=len(r);return r,st
        if st['search nodes']>=node_cap or st['register checks']>=check_cap:break
    return None,st

def split_register(F,P):
    H=set();Ds={p:set() for p in bitlist(P)}
    for m in F:
        a=m&P
        if not a:H.add(m)
        elif a.bit_count()==1:Ds[a].add(m^a)
        else:raise ValueError("register is not affine")
    return frozenset(H),[frozenset(d) for d in Ds.values()]

def combine(D,w):
    q=frozenset()
    for b in bitlist(w):q^=D[b.bit_length()-1]
    return q

def local_basis(D,U):
    """Basis change among equations; kernel of projection outside U.
    Keep dependent / zero equations, hence preserve multiplier count."""
    B={};local=[];others=[]
    for i,d in enumerate(D):
        q=d; w=1<<i
        while True:
            outside=[m for m in q if m&~U]
            if not outside:local.append((q,w));break
            m=max(outside)
            if m not in B:B[m]=(q,w);others.append((q,w));break
            r,a=B[m];q^=r;w^=a
    # All row additions above are elementary triangular transformations.
    assert len(local)+len(others)==len(D)
    assert len(echelon(w for _,w in local+others))==len(D)
    return [q for q,_ in local],[q for q,_ in others]

def reduce_constants(D,U,A):
    """Reduce every outside coefficient that is constant on feasible points.
    This also handles terms mixing a local variable with an outside variable."""
    terms=defaultdict(set)
    for m in D:terms[m&~U].add(m&U)
    out=set();removed=0
    for x,q in terms.items():
        c=value(q,A[0])
        if any(m for m in q) and all(value(q,a)==c for a in A):
            out.update([x] if c else []);removed+=len(q)-c
        else:out.update(x|m for m in q)
    return frozenset(out),removed

def reduce_ideal(D,U,Ds):
    """Canonical local quotient, ordered by degree then monomial mask.
    Never raises degree; unlike constant detachment can erase multiples
    of constraints arising from changes of the multiplier complement."""
    relations,num=local_relations(Ds,U,3)
    assert num
    B={};key=lambda m:(m.bit_count(),m)
    for r in relations:
        while r:
            p=max(r,key=key)
            if p in B:r^=B[p]
            else:B[p]=r;break
    co=defaultdict(set)
    for m in D:co[m&~U].add(m&U)
    out=set()
    for x,q in co.items():
        q=frozenset(q)
        for p,r in sorted(B.items(),key=lambda t:key(t[0]),reverse=True):
            if p in q:q^=r
        out.update(x|m for m in q)
    return frozenset(out)

def global_eliminate(G,V,blocks):
    """One fixed atlas. Discover local linear combinations of constraints
    and propagate them across ALL other equations. Frozen local equations
    certify the rewrites. No width oracle or original coordinates used."""
    P=V^sum(blocks);H,D=split_register(G,P);st=Counter();fixed=[]
    pending=list(blocks)
    while pending:
        changed=False
        for U in list(pending):
            # Existing source equations on earlier disjoint blocks cannot
            # contribute any nonconstant terms on this block. Constants in
            # those equations are retained in the source system.
            local,other=local_basis(D,U)
            local_nonzero=[q for q in local if q]
            if not local_nonzero:continue
            A=[a for a in assignments(U) if not any(value(q,a) for q in local)]
            if not A:return frozenset({1}),1,st|{'zero':1}
            # A weak single equation may not reveal all relations yet.
            # Freeze it, but revisit the block if another equation becomes local.
            fixed.extend((U,q) for q in local);D=other
            st['local equations']+=len(local_nonzero);st['passes']+=1
            all_local=[q for B,q in fixed if B==U]
            A=[a for a in assignments(U) if not any(value(q,a) for q in all_local)]
            if not A:return frozenset({1}),1,st|{'zero':1}
            D2=[]
            for d in D:
                q,c=reduce_constants(d,U,A);D2.append(q);st['terms detached']+=c
            D=D2;H,c=reduce_constants(H,U,A);st['core terms detached']+=c
            changed=True
        if not changed:break
    before=len(H)
    for U in blocks:
        Ds=[q for B,q in fixed if B==U]
        if Ds:H=reduce_ideal(H,U,Ds)
    st['core quotient delta']=before-len(H)
    st['unlocalized equations']=sum(bool(d) for d in D)
    st['blocks with constraints']=len({U for U,q in fixed if q})
    # Attach local multipliers immediately after their covector block in
    # concept, but coordinate numbering does not affect the exact sum.
    eq=[q for U,q in fixed]+D
    assert len(eq)==P.bit_count()
    F=H^frozenset(m|p for p,d in zip(bitlist(P),eq) for m in d)
    return F,V,st

def solve_atlas(F,V,S):
    R=complete_rows(S,V.bit_count());assert R is not None
    G=apply_chart(F,R); blocks=[];i=0
    for s in S:
        blocks.append(((1<<len(s))-1)<<i);i+=len(s)
    return global_eliminate(G,V,blocks)

def recover(F,V,tries=192,batches=1,seed=2601,valid_cap=12):
    t=perf_counter();G,st=candidates(F,V,tries,batches,seed)
    best=None
    def accept(S):
        nonlocal best
        H,W,s=solve_atlas(F,V,S);st['valid atlases']+=1
        score=(s['unlocalized equations'],factor_width(H,W),len(H))
        if best is None or score<best[0]:best=score,H,W,s
        return not score[0] or st['valid atlases']>=valid_cap
    S,s=choose_atlas(F,V,G,accept=accept);st.update(s)
    if best is None:return F,V,st,perf_counter()-t
    _,H,W,s=best;st.update(s)
    return H,W,st,perf_counter()-t

def planted_scramble(F,V,L,kind,seed):
    """Positive control only: retain ground-truth covectors for audit."""
    n=V.bit_count();bs=list(bitlist(V));R=bs[:];rng=Random(seed)
    piv=[x for _,xs,_,_,_ in L for x in xs];ops=[]
    if kind=='dense':ops=[rng.sample(bs,2) for _ in range(3*n)]
    elif kind=='pivot':
        for i in range(0,len(piv)-2,3):
            a,b,c=piv[i:i+3];ops.extend(((a,b),(b,c),(c,a)))
    else:raise ValueError(kind)
    for a,b in ops:
        F=substitute(F,a,{a,b});R=[r^b if r&a else r for r in R]
    S=[tuple(sorted(echelon(R[i:i+6]).values())) for i in range(0,n,8)]
    return F,S

def tests():
    rng=Random(2602);st=Counter()
    for n in range(3,10):
        V=(1<<n)-1;bs=list(bitlist(V))
        for _ in range(15):
            F=frozenset(m for m in monomials(V,3) if rng.random()<.18)
            R=bs[:]
            for _ in range(2*n):
                i,j=rng.sample(range(n),2);R[i]^=R[j]
            G=apply_chart(F,R)
            for x in assignments(V):
                z=sum(1<<i for i,r in enumerate(R) if parity(r&x))
                assert value(F,x)==value(G,z)
            st['chart identities']+=1
            assert affine_register(F,packed_tensor(F,n),V,R[:n-2])==(
                all((m&((1<<(n-2))|(1<<(n-1)))).bit_count()<2 for m in G))
            st['register checks']+=1
            U=3;P=V^U
            H=frozenset(m for m in monomials(U,2) if rng.random()<.5)
            F=H^frozenset(m|p for p in bitlist(P) for m in monomials(U,2) if rng.random()<.3)
            G,W,s=global_eliminate(F,V,[U]);assert gap(G,W)==gap(F,V)
            st['elimination identities']+=1
    for k in (1,2):
        F,H,V,L=dense_links(k,26020+k)
        F,S=planted_scramble(F,V,L,'dense',26030+k)
        G,W,s=solve_atlas(F,V,S)
        assert gap(G,W)==gap(F,V)==gap(H,V)
        st['scrambled identities']+=1
    print('PASS',dict(st),flush=True)

def bench():
    for kind in ('pivot','dense'):
        for k in (2,3,4,6,8,12,16) if kind=='pivot' else (2,3,4,6,8):
            seed=25100+k
            F,H,V,L=dense_links(k,seed);truth,_,_=exact_from_residues(H,V,max_width=16)
            F,S=planted_scramble(F,V,L,kind,25000+k)
            print('CASE',kind,k,'n',V.bit_count(),'width',factor_width(F,V),'terms',len(F),flush=True)
            for label in ('known atlas','blind'):
                t=perf_counter()
                if label=='known atlas':
                    G,W,st=solve_atlas(F,V,S)
                else:G,W,st,_=recover(F,V,tries=192 if kind=='dense' else 0,batches=4 if kind=='dense' else 0)
                elapsed=perf_counter()-t;w=factor_width(G,W);ok=False
                if w<=16:
                    a,_,_=exact_from_residues(G,W,max_width=16);assert a==truth;ok=True
                print(' ',label,'width',w,'terms',len(G),'stats',dict(st),'exact',ok,'prep',round(elapsed,4),flush=True)

def controls():
    rng=Random(2604)
    for n in (8,12,16,24,32):
        V=(1<<n)-1
        F=frozenset(m for m in monomials(V,3) if m.bit_count()==3 and rng.random()<.5)
        G,W,st,t=recover(F,V,tries=32,batches=1,valid_cap=4)
        if n<=16:assert gap(F,V)==gap(G,W)
        print('RANDOM',n,'unchanged',G==F,'width',factor_width(F,V),'->',factor_width(G,W),
              'stats',dict(st),'prep',round(t,4),flush=True)

def circuits():
    from fractions import Fraction
    from bqp_experiment_v5 import random_circuit,reference
    from cancellation_geometry_v16 import checkpoint,outcome
    from cancellation_geometry_v21 import reduce_sector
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
        G,W,stats,t=recover(F,V,tries=32,batches=1,valid_cap=4)
        print('  atlas width',factor_width(G,W),'stats',dict(stats),'prep',round(t,4),flush=True)
        if factor_width(G,W)<=16:
            a,_,_=exact_from_residues(G,W,max_width=16)
            assert a==truth
            print('  exact probability',float(p),flush=True)

if __name__=='__main__':
    import sys
    globals()[sys.argv[1]]()
