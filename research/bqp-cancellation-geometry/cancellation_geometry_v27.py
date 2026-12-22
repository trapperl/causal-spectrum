"""Round 27: recover an affine multiplier register from its complementary
cubic-null subspace using tensor brackets and a linear lifting system.

All proposals are checked against the full phase. Low-rank sampling and
block discovery are heuristic unless the stated separation conditions hold.
"""
from collections import Counter,defaultdict
from itertools import combinations
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist,binary_kernel,substitute
from cancellation_geometry_v17 import packed_tensor,contract,rows,matrix_rank,insert
from cancellation_geometry_v21 import echelon
from cancellation_geometry_v24 import monomials,value,assignments
from cancellation_geometry_v9 import gap
from cancellation_geometry_v26 import (affine_register,complete_rows,apply_chart,
    split_register,global_eliminate,solve_atlas,planted_scramble,parity)
from cancellation_geometry_v25 import dense_links
from cancellation_geometry_v6 import factor_width,exact_from_residues

def basis(A):
    return list(echelon(A).values())

def apply(rr,b):
    q=0
    for x in bitlist(b):q^=rr[x.bit_length()-1]
    return q

def bracket(M,a,b,n):
    return apply(rows(contract(M,a),n),b)

def span(A):
    S=[0]
    for a in A:S += [x^a for x in S]
    return S

def low_directions(M,n,draws=512,seed=2701,cap=4,kernel_cap=9,weight=2):
    """Random intersection of annihilators; avoid enumerating huge kernels.
    A fixed rank-r direction survives each independent test with probability
    2^-r. Adaptive stopping is only a proposal heuristic.
    """
    V=(1<<n)-1; rng=Random(seed);st=Counter();found=set();seen=set()
    def check(a,q=None):
        if not a or a in seen:return
        seen.add(a);st['rank tests']+=1
        if matrix_rank(contract(M,a) if q is None else q,n,cap)<=cap:
            found.add(a)
    for w in range(1,weight+1):
        for xs in combinations(bitlist(V),w):check(sum(xs))
    for _ in range(draws):
        K=list(binary_kernel(rows(contract(M,rng.getrandbits(n)),n),V))
        st['annihilator draws']+=1
        # Next test is restricted to K. Construct linear equations in its
        # coordinate coefficients directly, rather than enumerate all of K.
        for _ in range(2):
            if len(K)<=kernel_cap:break
            rr=rows(contract(M,rng.getrandbits(n)),n)
            images=[apply(rr,a) for a in K]
            E=[sum(1<<i for i,x in enumerate(images) if x&b) for b in bitlist(V)]
            C=list(binary_kernel(E,(1<<len(K))-1))
            K=[apply(K,c) for c in C];st['annihilator draws']+=1
        if len(K)>kernel_cap:
            st['large kernels skipped']+=1;continue
        S=[(0,0)]
        for a in K:
            q=contract(M,a);S += [(x^a,y^q) for x,y in S]
        for a,q in S[1:]:check(a,q)
    st['low rank directions']=len(found)
    return found,st

def cubic_null(M,Y,n):
    """Verify T(Y,Y,Y)=0 using the symmetric alternating polarization."""
    for i,a in enumerate(Y):
        rr=rows(contract(M,a),n)
        for j,b in enumerate(Y[i+1:],i+1):
            q=apply(rr,b)
            if any(parity(q&c) for c in Y[j+1:]):return False
    return True

def complementary_space(M,V,L):
    """For a cubic-null Y, brackets T(L,L,.) annihilate Y if L subset Y.
    If they span all of Y^perp, recover Y by their joint kernel.
    """
    n=V.bit_count();L=basis(L);B={}
    for i,a in enumerate(L):
        rr=rows(contract(M,a),n)
        for b in L[i+1:]:insert(B,apply(rr,b))
    W=list(B.values());Y=list(binary_kernel(W,V))
    if not W or not all(not parity(w&a) for w in W for a in L):return None,W
    if not cubic_null(M,Y,n):return None,W
    return Y,W

def linear_lift(M,V,Y,details=False):
    """Choose provisional complement A and lift a_i -> a_i + y_i.
    Solve T(a_i+y_i,a_j+y_j,z)=0 for every z in Y. The quadratic
    term vanishes because Y is cubic-null. Verify full phase separately.
    """
    n=V.bit_count();d=len(Y);B={}
    for y in Y:assert insert(B,y)
    A=[a for a in bitlist(V) if insert(B,a)]
    p=len(A);m=p*d
    if not p:return [],0,0
    R=[rows(contract(M,a),n) for a in A]
    Q=[[sum(1<<l for l,y in enumerate(Y) if parity(apply(r,z)&y))
        for z in Y] for r in R]
    # Incremental packed augmented GF(2) system; highest variable first.
    E={};rhsbit=1<<m;mask=rhsbit-1;equations=0
    for i,j in combinations(range(p),2):
        q=apply(R[i],A[j])
        for l,z in enumerate(Y):
            row=(Q[j][l]<<(i*d))^(Q[i][l]<<(j*d))
            row|=rhsbit if parity(q&z) else 0
            equations+=1
            while row&mask:
                k=(row&mask).bit_length()-1
                if k not in E:E[k]=row;break
                row^=E[k]
            else:
                if row:return None,len(E),equations
    x=0
    for k,row in sorted(E.items()):
        if bool(row&rhsbit)^bool(parity(row&x)):x|=1<<k
    P=[a^apply(Y,(x>>(i*d))&((1<<d)-1)) for i,a in enumerate(A)]
    if details:
        shifts=[]
        for f in bitlist(mask^sum(1<<k for k in E)):
            z=f
            for k,row in sorted(E.items()):
                if parity(row&z):z|=1<<k
            shifts.append([apply(Y,(z>>(i*d))&((1<<d)-1)) for i in range(p)])
        return P,len(E),equations,shifts
    return P,len(E),equations

def batch_values(F,V,X,requests,m):
    """Evaluate phase at packed vectors; a request is (X index, xor mask)."""
    n=V.bit_count();whole=(1<<m)-1;vals=[]
    terms=[tuple(b.bit_length()-1 for b in bitlist(a)) for a in F]
    for start in range(0,len(requests),64):
        R=requests[start:start+64];rr=[0]*n
        for j,(i,y) in enumerate(R):
            for k in range(n):
                a=X[i][k]^(whole if y>>k&1 else 0)
                rr[k]|=a<<(j*m)
        allbits=(1<<(m*len(R)))-1;out=0
        for term in terms:
            a=allbits
            for k in term:a&=rr[k]
            out^=a
        vals.extend((out>>(j*m))&whole for j in range(len(R)))
    return vals

def affine_restrict(P,shifts,E):
    """Solve linear equations on free parameters, retain homogeneous basis."""
    f=len(shifts);mask=(1<<f)-1;rhs=1<<f;B={}
    for r in E:
        while r&mask:
            k=(r&mask).bit_length()-1
            if k not in B:B[k]=r;break
            r^=B[k]
        else:
            if r:return None,None,len(B)
    def solve(x,inhom):
        for k,r in sorted(B.items()):
            if parity(x&r) ^ bool(inhom and r&rhs):x|=1<<k
        return x
    def shift(x):
        return [apply([s[i] for s in shifts],x) for i in range(len(P))]
    Q=[a^b for a,b in zip(P,shift(solve(0,True)))]
    T=[shift(solve(a,False)) for a in bitlist(mask^sum(1<<k for k in B))]
    return Q,T,len(B)

def align_local(F,V,M,Y,P,shifts,L):
    """For each intrinsic block, demand that a constraint with zero
    quadratic interaction there also have zero linear interaction.
    With y in cubic-null Y this is linear in lift parameters:
    Delta_y Delta_(p+u) F(0) = Delta_y Delta_p F(0) + B_H(y,u)
    whenever T(p,y,.)=0. No search over block combinations.
    """
    S=recover_blocks(M,V,P,L)
    if S is None:return P,shifts,Counter()
    n=V.bit_count();f=len(shifts);m=f+1;whole=(1<<m)-1
    X=[];requests=[];metadata=[]
    for B in S:
        # Isolate the primal block in Y by annihilating every OTHER
        # recovered block's covectors. For every multiplier combination
        # with zero quadratic interaction on this block, require zero
        # linear interaction as well.
        other=[b for C in S if C is not B for b in C]
        K=list(binary_kernel([sum(1<<i for i,y in enumerate(Y) if parity(b&y)) for b in other],(1<<len(Y))-1))
        K=[apply(Y,k) for k in K]
        # Kernel of T(p,K,.) restricted to current P.
        eq=[]
        for y in K:
            rr=rows(contract(M,y),n);A=[apply(rr,p) for p in P]
            eq.extend(sum(1<<i for i,a in enumerate(A) if a&b) for b in bitlist(V))
        for c in binary_kernel(eq,(1<<len(P))-1):
            p=apply(P,c);xx=[whole if p>>k&1 else 0 for k in range(n)]
            for j,s in enumerate(shifts):
                for b in bitlist(apply(s,c)):xx[b.bit_length()-1]^=1<<(j+1)
            i=len(X);X.append(xx);start=len(requests)
            requests.append((i,0));requests.extend((i,y) for y in K)
            metadata.append((start,K))
    vals=batch_values(F,V,X,requests,m);E=[];c=value(F,0)
    vals_y={y:value(F,y)^c for y in {y for _,K in metadata for y in K}}
    for start,K in metadata:
        for j,y in enumerate(K,start+1):
            v=vals[j]^vals[start]^(whole if vals_y[y] else 0)
            a=v&1
            row=sum(1<<i for i in range(f) if ((v>>(i+1))&1)^a)
            row|=(1<<f) if a else 0
            if row:E.append(row)
    Q,T,r=affine_restrict(P,shifts,E)
    st=Counter({'alignment equations':len(E),'alignment rank':r})
    if Q is None:return P,shifts,st|{'alignment inconsistent':1}
    st['aligned free parameters']=len(T)
    return Q,T,st

def phase_equations(F,V,P,shifts):
    """Exact quadratic ANF of every pairwise second difference at zero
    as a function of free lift coordinates. Each sampled phase lies in a
    coset of cubic-null Y, so degree <=2. Batch evaluations with bitsets.
    """
    f=len(shifts);n=V.bit_count();p=len(P)
    samples=[0]+[1<<i for i in range(f)]+[a|b for a,b in combinations([1<<i for i in range(f)],2)]
    m=len(samples);whole=(1<<m)-1
    params=[sum(1<<j for j,s in enumerate(samples) if s>>i&1) for i in range(f)]
    X=[]
    for i,a in enumerate(P):
        rr=[whole if a>>k&1 else 0 for k in range(n)]
        for j,s in enumerate(shifts):
            for b in bitlist(s[i]):rr[b.bit_length()-1]^=params[j]
        X.append(rr)
    pairs=list(combinations(range(p),2))
    # Batch in modest chunks to keep memory and bigint work bounded.
    requests=[(i,) for i in range(p)]+pairs;vals=[]
    terms=[tuple(b.bit_length()-1 for b in bitlist(a)) for a in F]
    for start in range(0,len(requests),32):
        R=requests[start:start+32];rr=[0]*n
        for j,req in enumerate(R):
            for k in range(n):
                a=X[req[0]][k]
                if len(req)==2:a^=X[req[1]][k]
                rr[k]|=a<<(j*m)
        allbits=(1<<(m*len(R)))-1;out=0
        for term in terms:
            a=allbits
            for k in term:a&=rr[k]
            out^=a
        vals.extend((out>>(j*m))&whole for j in range(len(R)))
    result=[]
    for l,(i,j) in enumerate(pairs):
        v=vals[i]^vals[j]^vals[p+l]^(whole if 0 in F else 0)
        c=v&1;q={0} if c else set();lin=[]
        for k in range(f):
            a=((v>>(k+1))&1)^c;lin.append(a)
            if a:q.add(1<<k)
        for k,s in enumerate(samples[f+1:],f+1):
            a,b=(x.bit_length()-1 for x in bitlist(s))
            if ((v>>k)&1)^c^lin[a]^lin[b]:q.add(s)
        if q:result.append(frozenset(q))
    return result

def solve_quadratic(D,V,budget=5000):
    """Bounded exact equation solver: linearize monomials only to extract
    consequences, eliminate affine variables, branch if necessary."""
    nodes=0;steps=Counter()
    def rec(D,V):
        nonlocal nodes
        nodes+=1
        if nodes>budget:return None
        # Linear elimination on polynomial rows; higher degrees first.
        B={};key=lambda m:(m.bit_count(),m)
        for d in D:
            while d:
                a=max(d,key=key)
                if a in B:d^=B[a]
                else:B[a]=d;break
        if 0 in B:return None
        if not B:return 0
        a=next((a for a in B if a.bit_count()==1),None)
        if a is not None:
            q=B.pop(a)^{a};steps['linear eliminations']+=1
            x=rec([substitute(d,a,q) for d in B.values()],V^a)
            if x is None:return None
            return x|(a if value(q,x) else 0)
        counts=Counter(b for d in B.values() for a in d for b in bitlist(a))
        a=max(counts,key=counts.get);steps['branches']+=1
        for b in (0,1):
            x=rec([substitute(d,a,{0} if b else set()) for d in B.values()],V^a)
            if x is not None:return x|(a if b else 0)
        return None
    x=rec(D,V);steps['correction nodes']=nodes
    if x is not None:assert not any(value(d,x) for d in D)
    return x,steps

def register(F,V,M,Y,L):
    result=linear_lift(M,V,Y,True)
    P,r,e=result[:3];st=Counter()
    if P is None:return None,r,e,st
    S=list(binary_kernel(P,V))
    if affine_register(F,M,V,S):return P,r,e,st
    shifts=result[3];st['lift free parameters']=len(shifts)
    # If the generic cubic lift isn't isotropic, require a different method.
    n=V.bit_count()
    if any(bracket(M,a,b,n) for a,b in combinations(P,2)):return None,r,e,st
    P0,shifts0=P,shifts
    P,shifts,s=align_local(F,V,M,Y,P,shifts,L);st.update(s)
    if affine_register(F,M,V,list(binary_kernel(P,V))):return P,r,e,st
    D=phase_equations(F,V,P,shifts)
    st['phase equations']=len(D);st['phase quadratic terms']=sum(m.bit_count()==2 for d in D for m in d)
    x,s=solve_quadratic(D,(1<<len(shifts))-1);st.update(s)
    if x is None and (P!=P0 or shifts!=shifts0):
        P,shifts=P0,shifts0
        x,s=solve_quadratic(phase_equations(F,V,P,shifts),(1<<len(shifts))-1)
        st.update(s);st['alignment fallback']+=1
    if x is None:return None,r,e,st
    for b in bitlist(x):
        P=[a^v for a,v in zip(P,shifts[b.bit_length()-1])]
    if not affine_register(F,M,V,list(binary_kernel(P,V))):return None,r,e,st
    return P,r,e,st

def recover_blocks(M,V,P,L,cap=8):
    """Derive blocks from constraint-span contractions T(P,y,.).
    Each low-rank neighbor direction proposes a covector subspace. Merge
    intersecting images; repeat until stable. No coordinate clique search.
    Overlaps can be imperfect on general inputs; reject oversized blocks.
    """
    n=V.bit_count();groups=[];B={};A=[]
    # Preserve sampled directions, rather than RREF combinations that
    # could mix otherwise disjoint regions.
    for a in sorted(L):
        if insert(B,a):A.append(a)
    components=[{a} for a in A]
    for i,a in enumerate(A):
        rr=rows(contract(M,a),n)
        for b in A[i+1:]:
            if not apply(rr,b):continue
            C=next(C for C in components if a in C)
            D=next(D for D in components if b in D)
            if C is not D:C.update(D);components.remove(D)
    for C in components:
        S=basis(bracket(M,a,p,n) for a in C for p in P)
        if not S:continue
        merged=True
        while merged:
            merged=False;rest=[]
            for T in groups:
                U=basis(S+T)
                if len(U)<len(S)+len(T):
                    S=U;merged=True
                else:rest.append(T)
            groups=rest
        groups.append(S)
    # Intersecting-at-once groups may still be dependent as a collection
    # (e.g. three distinct lines). Construct complement and check explicitly.
    if any(len(S)>cap for S in groups):return None
    if len(basis(s for S in groups for s in S))!=sum(map(len,groups)):return None
    if sum(map(len,groups))!=V.bit_count()-len(P):return None
    if any(parity(s&p) for S in groups for s in S for p in P):return None
    return groups

def recover(F,V,draws=512,seed=2701):
    t=perf_counter();n=V.bit_count();M=packed_tensor(F,n)
    L,st=low_directions(M,n,draws,seed);st['low span']=len(basis(L))
    Y,W=complementary_space(M,V,L);st['bracket rank']=len(W)
    if Y is None:return F,V,st|{'no complementary space':1},perf_counter()-t
    st['complement dim']=len(Y)
    P,r,e,s=register(F,V,M,Y,L);st.update(s);st['lift rank']=r;st['lift equations']=e
    if P is None:return F,V,st|{'no affine register':1},perf_counter()-t
    st['register dim']=len(P)
    S=recover_blocks(M,V,P,L)
    if S is None:return F,V,st|{'no block decomposition':1},perf_counter()-t
    st['blocks']=len(S);st['max block']=max(map(len,S))
    # Use BOTH recovered subspaces: the multiplier covectors annihilate
    # Y and the local covectors annihilate P. This avoids generating
    # artificial cubic terms from an arbitrary coordinate complement.
    R=complete_rows(S+[list(binary_kernel(Y,V))],n);assert R is not None
    G=apply_chart(F,R);blocks=[];i=0
    for B in S:
        blocks.append(((1<<len(B))-1)<<i);i+=len(B)
    H,D=split_register(G,V^sum(blocks));assert all(m.bit_count()<=2 for m in H)
    st['core before elimination']=len(H)
    H,W,s=global_eliminate(G,V,blocks);st.update(s)
    return H,W,st,perf_counter()-t

def bench():
    for kind in ('pivot','dense'):
        for k in ((2,3,4,6,8,12,16) if kind=='pivot' else (2,3,4,6,8,12)):
            F,H,V,L=dense_links(k,25100+k)
            truth,_,_=exact_from_residues(H,V,max_width=16)
            F,S=planted_scramble(F,V,L,kind,25000+k)
            print('CASE',kind,k,'n',V.bit_count(),'width',factor_width(F,V),'terms',len(F),flush=True)
            G,W,st,t=recover(F,V,draws=1024 if kind=='dense' else 0)
            w=factor_width(G,W);ok=False
            if w<=16:
                a,_,_=exact_from_residues(G,W,max_width=16);assert a==truth;ok=True
            print('   global',w,'terms',len(G),'stats',dict(st),'exact',ok,'prep',round(t,4),flush=True)

def tests():
    rng=Random(2703);st=Counter()
    for n in range(1,8):
        V=(1<<n)-1;terms=list(monomials(V,2))
        for _ in range(24):
            D=[frozenset(m for m in terms if rng.random()<.2) for _ in range(n)]
            truth=any(not any(value(d,x) for d in D) for x in assignments(V))
            x,_=solve_quadratic(D,V)
            assert (x is not None)==truth;st['quadratic solver']+=1
    # Test coefficient interpolation on random cubic phases with a cubic-null
    # Y and independent multiplier axes; all lift cosets have degree <=2.
    for _ in range(48):
        n=7;V=127;Y=[1,2,4,8];P=[16,32,64]
        F=frozenset(m for m in monomials(V,3) if (m.bit_count()<3 or m&112) and rng.random()<.25)
        shifts=[[rng.randrange(16) for p in P] for _ in range(4)]
        D=phase_equations(F,V,P,shifts)
        for t in range(16):
            Q=P[:]
            for b in bitlist(t):Q=[a^v for a,v in zip(Q,shifts[b.bit_length()-1])]
            diff=[value(F,a^b)^value(F,a)^value(F,b)^value(F,0) for a,b in combinations(Q,2)]
            assert (not any(diff))==(not any(value(d,t) for d in D))
        st['phase interpolation']+=1
        # Linear restriction returns only valid solutions and retains all.
        E=[rng.randrange(32) for _ in range(4)]
        Q,T,r=affine_restrict(P,shifts,E)
        truth={x for x in range(16) if all(parity(x&e)==bool(e&16) for e in E)}
        assert (Q is not None)==bool(truth)
        if Q is not None:
            def at(x):
                return tuple(a^apply([s[i] for s in shifts],x) for i,a in enumerate(P))
            actual={tuple(a^apply([s[i] for s in T],x) for i,a in enumerate(Q)) for x in range(1<<len(T))}
            assert actual=={at(x) for x in truth}
        st['affine restrictions']+=1
    for k in (1,2):
        for seed in range(3):
            F,H,V,L=dense_links(k,27050+seed)
            F,S=planted_scramble(F,V,L,'dense',27100+seed)
            G,W,s,t=recover(F,V,draws=256,seed=27200+seed)
            assert gap(G,W)==gap(F,V)==gap(H,V);st['full signed gaps']+=1
    print('PASS',dict(st),flush=True)

def controls():
    rng=Random(2704)
    for n in (8,12,16,24,32):
        V=(1<<n)-1
        F=frozenset(m for m in monomials(V,3) if m.bit_count()==3 and rng.random()<.5)
        G,W,st,t=recover(F,V,draws=64)
        if n<=16:assert gap(F,V)==gap(G,W)
        print('RANDOM',n,'width',factor_width(F,V),'->',factor_width(G,W),'unchanged',G==F,'stats',dict(st),'prep',round(t,4),flush=True)

def alternate():
    for k in (2,3,4,6,8):
        for seed in (27300+k,27400+k):
            F,H,V,L=dense_links(k,seed);truth,_,_=exact_from_residues(H,V,max_width=16)
            F,S=planted_scramble(F,V,L,'dense',seed+17)
            G,W,st,t=recover(F,V,draws=1024,seed=seed+1)
            w=factor_width(G,W);ok=False
            if w<=16:
                a,_,_=exact_from_residues(G,W,max_width=16);assert a==truth;ok=True
            print('HOLDOUT',k,seed,'width',factor_width(F,V),'->',w,'exact',ok,'stats',dict(st),'prep',round(t,4),flush=True)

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
        G,W,stats,t=recover(F,V,draws=96)
        print('  global width',factor_width(G,W),'stats',dict(stats),'prep',round(t,4),flush=True)
        if factor_width(G,W)<=16:
            a,_,_=exact_from_residues(G,W,max_width=16)
            assert a==truth
            print('  exact probability',float(p),flush=True)

if __name__=='__main__':
    import sys
    globals()[sys.argv[1]]()
