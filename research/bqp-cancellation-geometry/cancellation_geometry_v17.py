"""R17: reverse-engineer polynomial scaling via hidden quadratic subspaces.

For cubic ANF f, its third derivative is an alternating trilinear form T.
If f becomes quadratic on every coset of W (codimension k), then integrate
quadratic Gauss sums over 2^k cosets, no 2^n state vector.  Search for W
using ranks of T(a,.,.) and verify the whole restriction T|W=0 exactly.
Guaranteed recovery for rank-separated instances, not arbitrary BQP.
"""
from collections import Counter
from itertools import combinations
from random import Random
from time import perf_counter
from math import ceil,log2
from bqp_experiment_v5 import bitlist
from cancellation_geometry_v9 import gap
from cancellation_geometry_v16 import quadratic_gap

def insert(B,x):
    while x:
        p=x.bit_length()-1
        if p in B:x^=B[p]
        else:B[p]=x;return True
    return False

def complement(basis,n,limit=None):
    B={}
    for x in basis:insert(B,x)
    out=[]
    for i in range(n):
        x=1<<i
        if insert(B,x):
            out.append(x)
            if limit is not None and len(out)==limit:break
    return out

def span(basis):
    a=[0]
    for x in basis:a += [y^x for y in a]
    return a

def packed_tensor(f,n):
    """Each cubic coefficient contributes three symmetric matrix edges.
    Slice i represents T(e_i,.,.); quadratic/linear coefficients vanish."""
    M=[0]*n
    for m in f:
        if m.bit_count()!=3:continue
        a,b,c=[x.bit_length()-1 for x in bitlist(m)]
        for i,j,k in ((a,b,c),(b,a,c),(c,a,b)):
            M[i]^=(1<<(j*n+k))|(1<<(k*n+j))
    return M

def contract(M,a):
    q=0
    while a:
        b=a&-a;a^=b;q^=M[b.bit_length()-1]
    return q

def rows(q,n):
    mask=(1<<n)-1
    return [(q>>(i*n))&mask for i in range(n)]

def matrix_rank(q,n,limit=None):
    B={}
    for x in rows(q,n):
        if insert(B,x) and limit is not None and len(B)>limit:
            return len(B)
    return len(B)

def verify(M,W,n):
    """Exact—not statistical—check that T restricted to W^3 vanishes."""
    for a in W:
        rr=rows(contract(M,a),n)
        for b in W:
            u=0
            for x in bitlist(b):u^=rr[x.bit_length()-1]
            if any((u&c).bit_count()&1 for c in W):return False
    return True

def recover(M,n,k,rank_threshold=None):
    """Deterministic search with O(n*2^(k+1)) rank queries.
    Under the separation condition rank(T_a)<=2k iff a in W,
    any (k+1)-dimensional subspace disjoint from found vectors must meet W.
    Return None on failure; an output is independently checked.
    """
    threshold=2*k if rank_threshold is None else rank_threshold
    W=[];B={};queries=0
    while len(W)<n-k:
        C=complement(W,n,k+1)
        before=len(W)
        for a in span(C)[1:]:
            queries+=1
            if matrix_rank(contract(M,a),n,threshold)<=threshold:
                if insert(B,a):W.append(a)
                if len(W)==n-k:break
        if len(W)==before:return None,queries,'no low-rank direction'
    if not verify(M,W,n):return None,queries,'failed isotropy'
    return W,queries,'verified'

def obstruction(M,n,k,attempts=12,seed=1702):
    """A (k+1)-dimensional all-high-rank subspace cannot meet any
    codimension-k quadratic subspace except at zero; dimension says it must.
    An explicit certificate of nonexistence, not merely a failed search.
    Random proposals only; verification of every point is deterministic.
    """
    rng=Random(seed);queries=0
    for _ in range(attempts):
        B={};U=[]
        while len(U)<k+1:
            x=rng.getrandbits(n)
            if insert(B,x):U.append(x)
        good=True
        for a in span(U)[1:]:
            queries+=1
            if matrix_rank(contract(M,a),n,2*k)<=2*k:
                good=False;break
        if good:return U,queries
    return None,queries

def verify_obstruction(M,n,k,U):
    B={}
    return len(U)==k+1 and all(insert(B,x) for x in U) and all(
        matrix_rank(contract(M,a),n,2*k)>2*k for a in span(U)[1:])

def qgap(rr,L,c):
    """Quadratic signed sum, using symmetric GF(2) adjacency bit rows."""
    n=len(rr);V=(1<<n)-1;scale=0
    rr=rr[:]
    while True:
        x=next((i for i in range(n) if V>>i&1 and rr[i]&V),None)
        if x is None:
            if L&V:return 0
            g=1<<(scale+V.bit_count())
            return -g if c else g
        y=(rr[x]&V&-(rr[x]&V)).bit_length()-1
        V^=(1<<x)|(1<<y)
        A=rr[x]&V;B=rr[y]&V
        a=(L>>x)&1;b=(L>>y)&1
        L^=(A&B)^(B if a else 0)^(A if b else 0)
        c^=a&b
        for z in bitlist(A|B):
            i=z.bit_length()-1
            rr[i]^=((B if A&z else 0)^(A if B&z else 0))&~z
        scale+=1

def batch_values(f,points,n):
    """Bits of an integer are independent evaluation points. No hidden
    2^n vector: only the O(n^2) points needed for one quadratic coset."""
    bytecount=(len(points)+7)//8
    masks=[bytearray(bytecount) for _ in range(n)]
    for j,a in enumerate(points):
        for x in bitlist(a):masks[x.bit_length()-1][j//8]|=1<<(j%8)
    cols=[int.from_bytes(a,'little') for a in masks]
    allones=(1<<len(points))-1;out=0
    for m in f:
        z=allones
        for x in bitlist(m):z&=cols[x.bit_length()-1]
        out^=z
    return out

def solve_cosets(f,n,W):
    """Verified W gives 2^k quadratic restrictions (even when the
    quadratic coefficients change with coset). Return exact gap."""
    C=complement(W,n);d=len(W);pairs=list(combinations(range(d),2))
    offsets=span(C);total=0
    P=[0]+W+[W[i]^W[j] for i,j in pairs]
    for a in offsets:
        bits=batch_values(f,[a^x for x in P],n)
        c=bits&1
        L=((bits>>1)&((1<<d)-1))^(((1<<d)-1) if c else 0)
        rr=[0]*d
        for t,(i,j) in enumerate(pairs,1+d):
            if ((bits>>t)&1)^c^((L>>i)&1)^((L>>j)&1):
                rr[i]|=1<<j;rr[j]|=1<<i
        total+=qgap(rr,L,c)
    return total,len(offsets)

def planted(n,k,seed):
    """Dense random hidden linear forms times random quadratic functions.
    Only generator knows the forms. W is their common kernel.
    Quadratic and linear lower-order terms are arbitrary."""
    rng=Random(seed);f=set()
    forms=[(1<<i)|sum(1<<j for j in range(k,n) if rng.getrandbits(1)) for i in range(k)]
    for a in forms:
        for i,j in combinations(range(n),2):
            if rng.getrandbits(1):
                m=(1<<i)|(1<<j)
                for x in bitlist(a):f.symmetric_difference_update({m|x})
    for i in range(n):
        if rng.getrandbits(1):f.symmetric_difference_update({1<<i})
    for i,j in combinations(range(n),2):
        if rng.getrandbits(1):f.symmetric_difference_update({(1<<i)|(1<<j)})
    if rng.getrandbits(1):f.symmetric_difference_update({0})
    W=[(1<<j)|sum(1<<i for i,a in enumerate(forms) if a>>j&1) for j in range(k,n)]
    return frozenset(f),W

def axis_cover(f,n,k):
    """Greedy coordinate-only cubic cover, just a baseline."""
    cubics={m for m in f if m.bit_count()==3};used=0
    while cubics:
        count=Counter(x for m in cubics for x in bitlist(m))
        x=max(count,key=lambda x:(count[x],-x));used+=1
        cubics={m for m in cubics if not m&x}
    return used

def test():
    rng=Random(1701);counts=Counter()
    for n in range(1,10):
        for i in range(25):
            q=frozenset(m for m in range(1<<n) if m.bit_count()<=2 and rng.random()<.3)
            rr=[0]*n;L=0
            for m in q:
                if m.bit_count()==2:
                    a,b=[x.bit_length()-1 for x in bitlist(m)]
                    rr[a]|=1<<b;rr[b]|=1<<a
                elif m:L|=m
            assert qgap(rr,L,int(0 in q))==quadratic_gap(q,(1<<n)-1)==gap(q,(1<<n)-1)
            counts['quadratic']+=1
    for n in range(4,11):
        for seed in range(12):
            k=min(2,n//3);f,W=planted(n,k,seed)
            M=packed_tensor(f,n);assert verify(M,W,n)
            U,_=obstruction(M,n,k,attempts=2)
            assert U is None
            counts['no false obstruction']+=1
            truth=gap(f,(1<<n)-1)
            got,cosets=solve_cosets(f,n,W);assert truth==got
            found,queries,reason=recover(M,n,k)
            if found is not None:
                assert solve_cosets(f,n,found)[0]==truth
                counts['recovered']+=1
            else:counts['safe rejection']+=1
            counts['hidden coset']+=1
    print('PASS',dict(counts),flush=True)

def bench():
    for n,k in ((12,2),(16,2),(24,3),(32,3),(48,4),(64,4),(96,5)):
        f,W=planted(n,k,17000+n)
        st=perf_counter();M=packed_tensor(f,n)
        P,q,why=recover(M,n,k)
        rec=perf_counter()-st
        if P is None:
            print('PLANTED',n,k,'rejected',why,'queries',q,flush=True);continue
        st=perf_counter();g,c=solve_cosets(f,n,P);sol=perf_counter()-st
        assert g==solve_cosets(f,n,W)[0]
        print('PLANTED',n,'k',k,'terms',len(f),'axis cover greedy',axis_cover(f,n,k),
              'queries',q,'cosets',c,'recovery',round(rec,3),'solve',round(sol,3),
              'gap',g,flush=True)
    for n,k in ((16,2),(24,3),(32,3),(48,4),(64,4)):
        rng=Random(17070+n)
        f=frozenset((1<<i)|(1<<j)|(1<<z) for i,j,z in combinations(range(n),3) if rng.random()<.4)
        M=packed_tensor(f,n);W,q,why=recover(M,n,k)
        print('UNPLANTED',n,'k',k,'queries',q,why,flush=True)
        if W is not None:assert verify(M,W,n)

def compact(f,v):
    """Relabel sparse bit positions to a contiguous coordinate space."""
    idx={x:1<<i for i,x in enumerate(bitlist(v))}
    return frozenset(sum(idx[x] for x in bitlist(m)) for m in f)

def circuits():
    from bqp_experiment_v5 import random_circuit,reference
    from cancellation_geometry_v16 import checkpoint
    from cancellation_geometry_v8 import stress
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(16,270,2027),
                     (10,110,1402),(14,170,1404)):
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        f,v,den=checkpoint(g,n);f=compact(f,v);N=v.bit_count()
        M=packed_tensor(f,N)
        k=max(1,ceil(log2(max(2,N))))
        st=perf_counter();W,q,why=recover(M,N,k)
        print('CIRCUIT',seed,'n',N,'k',k,'queries',q,'status',why,'sec',round(perf_counter()-st,3),flush=True)
        if W is None:
            U,queries=obstruction(M,N,k)
            if U is not None:assert verify_obstruction(M,N,k,U)
            print('OBSTRUCTION',seed,'k',k,'certified',U is not None,'queries',queries,'basis',U,flush=True)
            if U is not None:
                U2,q2=obstruction(M,N,k+2,attempts=4)
                if U2 is not None:assert verify_obstruction(M,N,k+2,U2)
                print('STRONGER OBSTRUCTION',seed,'k',k+2,'certified',U2 is not None,'queries',q2,'basis',U2,flush=True)
        if W is not None:
            val,c=solve_cosets(f,N,W)
            assert val==(1-2*reference(g,n)[0])*den
            print('verified circuit gap',val,'cosets',c,flush=True)

if __name__=='__main__':
    import sys
    if 'test' in sys.argv:test()
    if 'bench' in sys.argv:bench()
    if 'circuits' in sys.argv:circuits()
