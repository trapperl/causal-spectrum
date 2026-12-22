"""Regression and independent dense checks for the direct gap inequalities."""
from collections import Counter
from random import Random
import numpy as np
from bqp_experiment_v5 import reference
from gap_sign import Q, compact, optimize, verify, decide, advance


def dense(g,n):
    I = np.eye(1<<n)
    x = np.arange(len(I))
    t = 1<<g[-1]
    if g[0]=='H':
        return (I*(1-2*((x&t)>0))+I[x^t])/np.sqrt(2)
    c = sum(1<<i for i in g[1:-1])
    return I[x^(t*((x&c)==c))]


def check_hessian(gates,o,p,n):
    D = 1<<n
    L = len(gates)
    # Variables are all free cut vectors and then the initial scale.
    N = L*D
    H = np.zeros((N+1,N+1))
    for i,g in enumerate(gates):
        R = np.zeros((D,N+1))
        R[:,i*D:(i+1)*D] = np.eye(D)
        U = dense(g,n)
        if i:
            R[:,(i-1)*D:i*D] = -U
        else:
            R[:,-1] = -U[:,0]
        H += 4*L*(R.T@R)
    H[N-D:N,N-D:N] += (4/3)*np.diag(1-((np.arange(D)>>o)&1))
    H[-1,-1] -= 0.5
    delta = 0.5-float(p)
    if delta:
        sign,logdet = np.linalg.slogdet(H)
        assert sign==np.sign(delta)
        predicted = N*np.log(4*L)+(D//2)*np.log(4/3)+np.log(abs(delta))
        assert abs(logdet-predicted)<1e-8
    if abs(delta)>=1/6-1e-12:
        assert np.linalg.norm(np.linalg.inv(H),ord=2)<=7*(L+1)+1e-8
        from verify_preparation import filter_counts
        K=np.diag(filter_counts(n)[0])
        for g in gates:
            G=dense(g,n)
            K=G@K@G.T
        E=np.diag((np.arange(D)>>o)&1)
        for s in (0.0,0.25,0.75,1.0):
            psi=np.eye(D)[:,0]
            for g in gates:
                psi=dense(g,n)@psi
            A=E@(s*K+(1-s)*np.outer(psi,psi))@E
            assert np.linalg.slogdet(np.eye(D)-2*A)[0]==np.sign(delta)


def random_case(rng,n,L):
    gates=[]
    for _ in range(L):
        op,k=rng.choice([('H',1),('H',1),('X',1),('CX',2),('CCX',3)][:n+2])
        gates.append((op,*rng.sample(range(n),k)))
    return gates,rng.randrange(n)


def main():
    rng=Random(76813)
    for i in range(50):
        gates,out=random_case(rng,3,rng.randint(1,6))
        gates,out=compact(gates,out)
        n=max([out]+[q for g in gates for q in g[1:]])+1
        p=reference(gates,out)[0]
        check_hessian(gates,out,p,n)
        for bit in (0,1):
            path=optimize(gates,out,bit,[range(1<<n)]*len(gates))
            assert verify(gates,out,bit,path)==(1-p if bit else p)
    print('50 dense matrix checks, 100 exact unrestricted minima')
    counts=Counter()
    for _ in range(200):
        gates,out=random_case(rng,4,rng.randint(3,13))
        p=reference(gates,out)[0]
        ans=decide(gates,out,cap=rng.randrange(1,10))
        if not ans:
            counts['abstained']+=1
            continue
        bit,s,path,how=ans
        counts[how]+=1
        assert s==verify(gates,out,bit,path)<Q(1,2)
        assert (1-p if bit else p)<=s
        gs,_=compact(gates,out)
        state={0:1}
        h=0
        for i,(g,row) in enumerate(zip(gs,path),1):
            state=advance(g,state)
            h+=g[0]=='H'
            err=Q(sum((state.get(j,0)-row.get(j,0))**2
                      for j in state.keys()|row.keys()),1<<h)
            assert err<Q(i,8*len(gs))
    print('200 capped checks',dict(counts))
    for flip in (0,1):
        g=[('H',q) for q in range(6)]+[('CCX',0,1,6)]+[('X',6)]*flip
        ans=decide(g,6,cap=63,max_variables=256)
        bit,s,path,how=ans
        assert how=='optimized' and bit==flip
        assert verify(g,6,bit,path)==s<Q(1,2)
        assert reference(g,6)[0]==Q(1+2*flip,4)
        assert max(map(len,path))==63
        print('63 of 64 labels, optimized certificate',bit,s)
    assert decide([('H',0)]) is None
    assert decide([])[:2]==(0,Q(0))
    assert decide([('X',10**8)],10**8)[:2]==(1,Q(0))
    assert verify([('H',0)],0,0,[{0:1}])==2
    print('Equality, empty input, sparse labels and omitted amplitude verified')


if __name__=='__main__':
    main()
