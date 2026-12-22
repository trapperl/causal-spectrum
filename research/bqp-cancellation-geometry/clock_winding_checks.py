"""Independent dense diagnostics only. Production winding code does not build a clock."""
from itertools import product
from random import Random
import numpy as np
from bqp_experiment_v5 import reference
from gap_sign_checks import dense,random_case


def clock(gates,n,out,z):
    D=1<<n
    u=[dense(g,n) for g in gates]
    P=np.diag((np.arange(D)>>out)&1)
    R=np.zeros((D,D))
    R[0,0]=1
    steps=u+[(1-z)*P]+[g.T for g in u[::-1]]+[R]
    m=len(steps)
    T=np.zeros((m*D,m*D),dtype=complex)
    for i,g in enumerate(steps):
        j=(i+1)%m
        T[j*D:(j+1)*D,i*D:(i+1)*D]=g
    return T


def main():
    rng=Random(34313)
    nchecks=0
    for _ in range(40):
        L=rng.randrange(1,6)
        gates,out=random_case(rng,3,L)
        m=2*L+2
        p=float(reference(gates,out)[0])
        for z in [1,-1,1j,-1j,0.6+0.8j]:
            T=clock(gates,3,out,z)
            M=np.eye(len(T))-T
            assert abs(np.linalg.det(M)-(1-p+z*p))<1e-9
            assert abs(np.trace(np.linalg.matrix_power(T,m))-m*(1-z)*p)<1e-9
            if abs(1-2*p)>=1/3-1e-12:
                assert np.linalg.cond(M)<=42*m+1e-8
            nchecks+=1
    print(nchecks,'clock determinant and full-lap checks, including conditioning on promised inputs')
    # Compare all short words on two circuits of the same length with opposite answers.
    # Extra phases on the clock rows distinguish visits to different clock positions.
    options=[]
    for gates in [[('H',0),('H',0),('X',1)],[('H',0),('H',0),('X',0)]]:
        T=clock(gates,2,0,1j)
        V=clock(gates,2,0,-1)
        W=np.diag(np.repeat(np.arange(1,9)/8,4))
        options.append([W@T,V.conj().T@W])
    total=0
    for length in range(1,8):
        for word in product(range(2),repeat=length):
            traces=[]
            for pair in options:
                A=np.eye(32)
                for op in word:
                    A=pair[op]@A
                traces.append(np.trace(A))
            assert abs(traces[0]-traces[1])<1e-9
            total+=1
    print(total,'mixed short clock traces match across opposite answers')


if __name__=='__main__':
    main()
