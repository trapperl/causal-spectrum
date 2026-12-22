"""Independent checks of the two mathematical arguments in the audit. NumPy only."""
from functools import cache
from itertools import product
import numpy as np
from fractions import Fraction as Q

@cache
def mul(a,b,m):
    # Tower basis, adjoining t with t^2 = t + top_basis_element.
    if m==1:
        return a&b
    d=m//2
    u,v=a%(1<<d),a>>d
    w,z=b%(1<<d),b>>d
    h=mul(v,z,d)
    return (mul(u,w,d)^mul(1<<(d-1),h,d))|((mul(u,z,d)^mul(v,w,d)^h)<<d)

def cubic(m):
    return [(i,m+j,2*m+k) for i,j,k in product(range(m),repeat=3)
            if mul(mul(1<<i,1<<j,m),1<<k,m)>>(m-1)]

def phase(x,terms):
    return (-1)**(sum(all(x>>i&1 for i in term) for term in terms)%2)

def check_derivatives(m):
    terms=cubic(m)
    n=3*m
    vals=np.array([phase(x,terms) for x in range(1<<n)],dtype=int)
    # Every nonzero derivative has polar rank at least 2m.
    for a in range(1,1<<n):
        rows=[]
        for i in range(n):
            row=0
            for j in range(n):
                s=1
                for u in (0,1<<i):
                    for v in (0,1<<j):
                        s*=vals[u^v]*vals[u^v^a]
                row|=int(s<0)<<j
            for r in rows:
                row=min(row,row^r)
            if row:
                rows.append(row)
        assert len(rows)==2*m
    print(f'm={m}, {len(terms)} CCZ gates, all {2**n-1} nonzero derivative ranks equal {2*m}')

def hadamard(x,n):
    x=x.copy()
    for j in range(n):
        a=x.reshape(-1,2,1<<j)
        p,q=a[:,0].copy(),a[:,1].copy()
        a[:,0],a[:,1]=p+q,p-q
    return x/np.sqrt(1<<n)

def check_double():
    # Small sizes test the algebra only. The asymptotic bound is proved separately.
    m=1
    n=12*m
    v=np.zeros(1<<n)
    v[0:2]=[0.6,0.8]
    signs1=np.array([phase(i,cubic(m)) for i in range(1<<(3*m))])
    terms=cubic(4*m)
    signs2=np.array([phase(i,terms) for i in range(1<<n)])
    x=v.copy()
    x[:8]=hadamard(x[:8],3)*signs1
    x=hadamard(x,n)*signs2
    y=hadamard(x*signs2,n)
    y[:8]=hadamard(y[:8]*signs1,3)
    assert np.linalg.norm(y-v)<1e-12
    # Every X mask and all Z masks, by fast Walsh transform.
    idx=np.arange(len(x))
    peak=peak_shift=0
    for u in idx:
        z=hadamard(x*x[idx^u],n)*np.sqrt(len(x))
        if u==0:
            z[0]=0
        else:
            peak_shift=max(peak_shift,abs(z).max())
        peak=max(peak,abs(z).max())
    assert peak_shift<=0.5+1e-12 and peak<=1+1e-12
    print(f'12-wire small two-stage inversion error {np.linalg.norm(y-v):.2g}, max shifted Pauli mean {peak_shift:.6g} (bound 0.5)')

def check_match():
    # A separate small analytic state satisfying epsilon=1/32 via a single cubic.
    m=5
    # x^5+x^2+1, ordinary polynomial basis (m is not a tower dimension)
    def times(x,y):
        p=0
        while y:
            if y&1:
                p^=x
            y>>=1
            x<<=1
            if x>>5:
                x^=37
        return p
    for x in range(1,32):
        assert len({times(x,y) for y in range(32)})==32
    idx=np.arange(1<<15)
    def signs(z):
        return np.array([(-1)**int(i&z).bit_count() for i in idx])
    b=np.array([(-1)**(times(times(int(i)&31,(int(i)>>5)&31),int(i)>>10)&1)
                for i in idx])/np.sqrt(len(idx))
    a=b*signs(1)
    # signed shifts with one nonzero X bit, both signs reversed by Z on bit zero
    P=[(1,0),(1,32)]
    def op(u,z,v):
        return (signs(z)*v)[idx^u]
    def means(v):
        return np.array([v@op(u,z,v) for u,z in P])
    A,B=means(a),means(b)
    D=np.array([op(u,z,b) for u,z in P]).T
    G=D.T@D
    t=np.zeros(2)
    for _ in range(14):
        d=D@t
        t=(A-B)/2-(G-np.eye(2))@t+A*(2*B@t+d@d)/2-means(d)/2
    out=b+D@t
    out/=np.linalg.norm(out)
    err=max(abs(A-means(out)))
    assert err<1e-12 and min(abs(A-B))>0.05 and max(abs(t))<=1/16
    assert (b@out)**2>2/3 and abs(b@a)<1e-12
    print(f'Pure state interpolation, {len(P)} means. Original difference {max(abs(A-B)):.6g}, final error {err:.3g}, fidelity to opposite state {(b@out)**2:.8f}')

def check_constants():
    r=e=Q(1,16)
    lip=r+r*e+2*r*(1+r)*(1+e)
    assert lip<Q(1,4) and 16*r*e*(1+r)<Q(1,9)
    print('Fixed point Lipschitz upper bound', lip, 'and conservative squared distance bound',16*r*e*(1+r))
    # Exhaustive grid check for the sign convention and the amplified thresholds.
    for i in range(4097):
        p=Q(i,4096)
        if p<=Q(1,3) or p>=Q(2,3):
            g=3*p*p-2*p**3
            assert (g<=Q(7,27)) if p<=Q(1,3) else (g>=Q(20,27))

if __name__=='__main__':
    check_constants()
    for m in (1,2,4):
        check_derivatives(m)
    check_double()
    check_match()
