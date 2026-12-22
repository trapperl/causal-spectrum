"""Finite checks for preparation constraints and mixed traces. Requires NumPy."""
from fractions import Fraction
from itertools import product, combinations
from random import Random
from functools import cache
import numpy as np

rng = Random(10241)

def signs(n):
    return np.array([1 - 2*(i.bit_count() & 1) for i in range(1 << n)],dtype=np.int64)

@cache
def multiply(x,y,d):
    # Each quadratic tower step has t^2=t+c where c is the top basis bit.
    if d == 1:
        return x & y
    h=d//2
    a,b=x%(1<<h),x>>h
    u,v=y%(1<<h),y>>h
    bv=multiply(b,v,h)
    return ((multiply(a,u,h)^multiply(1<<(h-1),bv,h)) |
            ((multiply(a,v,h)^multiply(b,u,h)^bv)<<h))

def filter_counts(n):
    d=1
    while (1 << d) < max(8*n,n*n):
        d*=2
    q=1 << d
    freq=np.zeros(1<<n,dtype=np.int64)
    for a in range(q):
        seq=[1]
        for i in range(1,n):
            seq.append(multiply(seq[-1],a,d))
        for b in range(q):
            mask=sum(((b&x).bit_count()%2)<<j for j,x in enumerate(seq))
            freq[mask]+=1
    assert freq.sum()==q*q
    chi=signs(n)
    eig=np.array([int(freq@chi[np.arange(1<<n)&x]) for x in range(1<<n)])
    assert eig[0]==q*q and min(eig)>=0 and max(eig[1:]) <= (n-1)*q
    assert max(eig[1:])*8 <= q*q
    k=1
    while 2**(n+3)>max(2,n)**k:
        k+=1
    leak=sum(Fraction(int(x),q*q)**k for x in eig[1:])
    assert leak<=Fraction(1,8)
    return eig/(q*q),k

def gate(n):
    # Dense independent simulation, wire zero is least significant.
    size=1<<n
    I=np.eye(size)
    idx=np.arange(size)
    target=rng.randrange(n)
    bit=1<<target
    arity=rng.randrange(min(3,n)+1)
    if arity==0:
        return (I*signs(n)[idx&bit] + I[idx^bit])/np.sqrt(2)
    c=sum(1<<i for i in rng.sample([j for j in range(n) if j!=target],arity-1))
    return I[idx ^ (bit*((idx&c)==c))]

def check_filters():
    count=0
    for n in range(1,9):
        eig,k=filter_counts(n)
        z=signs(n)[np.arange(1<<n)&1]
        for _ in range(4):
            A=np.eye(len(z))
            B=A.copy()
            for _ in range(10):
                A=gate(n)@A
                B=gate(n)@B
            F=B.T@(z[:,None]*B)
            K=(A*eig)@A.T
            rho=np.outer(A[:,0],A[:,0])
            pred=np.trace(F@np.linalg.matrix_power(K,k))
            mu=float((B@A[:,0])**2@z)
            assert abs(pred-mu)<=1/8+1e-10
            E=(np.eye(len(z))-F)/2
            lam=np.linalg.eigvalsh(E@K@E)[-1]
            p=(1-mu)/2
            assert p-1e-10 <=lam<=p+(1-p)*max(eig[1:])+1e-10
            if p<=1/3:
                assert lam<=5/12+1e-10
            if p>=2/3:
                assert lam>=2/3-1e-10
            for i in range(1<<n):
                weight=np.dot(signs(n)[np.arange(1<<n)&i],eig**k)
                assert abs(weight-1)<1/8
            assert np.allclose(A@np.diag([1]+[0]*(len(z)-1))@A.T,rho)
            for _ in range(3):
                C=(A*signs(n)[np.arange(len(z))&rng.randrange(len(z))])@A.T
                assert np.allclose(C@rho,rho)
            count+=1
        print(f'n={n}, k={k}, distinct off-target eigenvalues={len(set(eig[1:]))}, trace leakage={sum(eig[1:]**k):.5g}')
    print(count,'circuits checked with projector, code constraints, spectral and trace tests')

def symmetric(n):
    for entries in product([0,1],repeat=n*(n+1)//2):
        rows=[0]*n
        for (i,j),a in zip(combinations(range(n+1),2),entries):
            j-=1
            rows[i]|=a<<j
            rows[j]|=a<<i
        yield rows

def apply(rows,x):
    return sum(((x&r).bit_count()&1)<<i for i,r in enumerate(rows))

def check_hiding():
    for m in range(1,5):
        N=1<<m
        vals=signs(m)
        counts=np.zeros((N,N),dtype=int)
        total=0
        for rows in symmetric(m):
            total+=1
            diag=sum(((row>>i)&1)<<i for i,row in enumerate(rows))
            xs=np.arange(N)
            ys=np.array([apply(rows,int(x)) for x in xs])
            assert np.array_equal(vals[xs&ys],vals[xs&diag])
            for t in range(N):
                s=diag^ys[t]
                counts[t,s]+=1
                # All s masks simultaneously, by Walsh transform on the graph.
                actual=vals[xs&ys]*vals[t&ys]
                T=vals[xs[:,None]&xs]@actual
                assert T[s]==N and np.count_nonzero(T)==1
        assert counts.max()*N<=2*total
        print(f'm={m}, all {total} symmetric matrices, max fraction revealing flip={Fraction(int(counts.max()),total)}')
    # Independent dense noncommuting source and two opposite extensions.
    m=3
    N=1<<m
    f=np.array([(-1)**((x&y).bit_count()) for y in range(N) for x in range(N)])
    masks=[(1,0),(2,0),(0,1)]
    rows=next(rows for rows in symmetric(m) if all(
        any(((x&apply(rows,x))^(s&x)^(t&apply(rows,x))).bit_count()&1
            for x in range(N)) for s,t in masks))
    g=f.copy()
    for x in range(N):
        g[x+N*apply(rows,x)]*=-1

    # H,H,CCX into third qubit gives probability 1/4.
    H=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    U=np.kron(np.eye(2),np.kron(H,H))[[0,1,2,7,4,5,6,3]]
    F=U.T@np.diag([1]*4+[-1]*4)@U
    first=np.kron(np.diag(f),F)
    second=np.kron(np.diag(g),F)
    assert np.isclose(first[0,0],0.5) and np.isclose(second[0,0],-0.5)
    for s,t in masks:
        C=signs(9)[np.arange(512)&(((s+t*N)<<3)|1)]
        assert np.isclose(np.trace(first*C),np.trace(second*C))
        Z=signs(9)[np.arange(512)&4]
        def trace_word(V):
            return np.trace(((V*Z)@V*Z)@V*C)
        assert np.isclose(trace_word(first),trace_word(second))
    print('Coherent source and opposite extension, p=1/4 and p=3/4, mixed traces agree')

def check_borrowed():
    def gates(controls,target,free):
        if len(controls)<=2:
            return [(sum(1<<i for i in controls),1<<target)]
        d=free[0]
        h=(len(controls)+1)//2
        A=gates(controls[:h],d,free[1:])
        B=gates([d]+controls[h:],target,free[1:])
        return (A+B)*2
    for m in range(1,9):
        circuit=gates(list(range(m)),m,list(range(m+1,2*m+1)))
        original=np.arange(1<<(2*m+1))
        encoded=original.copy()
        for mask,target in circuit:
            encoded ^= ((encoded&mask)==mask)*target
        allbits=(1<<m)-1
        assert np.array_equal(encoded, original ^ (((original&allbits)==allbits)*(1<<m)))
    print('Borrowed-wire toggle for 1 through 8 controls verified on all basis states')

if __name__=='__main__':
    check_filters()
    check_hiding()
    check_borrowed()
