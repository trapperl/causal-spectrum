"""Tests for exact switching and a forced cut, using integer amplitudes."""
from collections import Counter
from fractions import Fraction
from random import Random
from itertools import product
from switch_readout import evaluate, from_cubic, to_cubic, entry, pivots, phase_components
from bqp_experiment_v5 import reference, parity, prefix_symmetries


def layered(m,rounds,flip=False):
    """Each stage transfers a parity coherently and temporarily exposes m cubics."""
    g = []
    o = 0
    banks = []
    for j in range(rounds):
        z = 1+j*(1+5*m)
        bank = [(i,i+1,i+2,i+3,i+4) for i in range(z+1,z+1+5*m,5)]
        banks.append((z,bank))
        for a,b,c,r,s in bank:
            g += [('H',a),('H',b),('H',c),('CX',b,r),('CX',c,s)]
        if not j:
            a,b,c,r,s=bank[0]
            g.append(('CX',a,r))
    for z,bank in banks:
        g += [('H',o),('H',z),('CX',o,z),('H',o)]
        g += [('CCX',a,c,s) for a,b,c,r,s in bank]
        g += [('CCX',a,b,r) for a,b,c,r,s in bank]
        g += [('CCX',r,c,o) for a,b,c,r,s in bank]
        g += [('CCX',s,b,o) for a,b,c,r,s in bank]
    return g+[('X',o)]*flip,o


def obstruction(m,flip=False):
    assert m>=3 and m%2==1
    g = []
    for a in range(0,3*m,3):
        g += [('H',a),('H',a+1),('CCX',a,a+1,a+2)]
    g.append(('CX',2,1))
    # Phase graph K_(2,m-2) plus its hub edge. Both sweeps are ordered by the hubs.
    g += [('H',0)] + [('CX',3*j,0) for j in range(2,m)] + [('CX',3,0)]
    cut = len(g)
    g += [('H',0),('H',3)] + [('CX',3*j,3) for j in range(2,m)] + [('H',3)]
    for a in range(0,3*m,3):
        g += [('CCX',a,a+1,a+2),('CCX',a,a+2,a+1),('H',a)]
    g += [('CX',3*j,0) for j in range(1,m)]
    return g+[('X',0)]*flip,0,cut


def local_checks():
    # O = W^dagger X_a W, where W is the pair of Toffolis on one triple.
    def W(x,reverse=False):
        a,b,c=x&1,(x>>1)&1,x>>2
        if reverse:
            b ^= a & c
            c ^= a & b
        else:
            c ^= a & b
            b ^= a & c
        return a+2*b+4*c
    graph = {x | (W(W(x)^1,True)<<3) for x in range(8)}
    counts = Counter(abs(sum((-1)**parity(z&b) for b in graph if (b^x) in graph))
                     for x,z in product(range(64),repeat=2))
    assert counts == {8:2,4:120,2:512,0:3462}
    fourth = sum(v*Fraction(k,8)**4 for k,v in counts.items())/64
    assert fourth==Fraction(23,128)
    terms = [x | z<<3 for x,z in product(range(8),repeat=2)
             if sum((-1)**parity(z&b) for b in range(8) if W(W(b)^1,True)==(b^x))]
    assert len(terms)==16 and len(pivots(terms))==6
    assert all(abs(sum((-1)**parity((u>>3)&b) for b in range(8)
                       if W(W(b)^1,True)==(b^(u&7))))==2 for u in terms)
    print('local moment',fourth,'Pauli support',len(terms),'nullity',6-1)


def couple(m, source, output):
    """All ordinary triples. Phase-couple the first hub to a disjoint source."""
    g,o,_ = obstruction(m,True)
    g.remove(('CX',2,1))
    pos = g.index(('CCX',0,1,2),3*m+1)
    q = output+3*m
    shifted = [(op,*(a+3*m for a in qs)) for op,*qs in source]
    return g[:pos]+shifted+[('H',0),('CX',q,0),('H',0)]+g[pos:],o


def brute_bound(gates,out,n):
    """Independent full matrices for small n. Compute the least k for success."""
    import numpy as np
    d = 1<<n
    m = np.diag([1-2*((j>>out)&1) for j in range(d)]).astype(np.int64)
    size = d*d
    labels = np.arange(size)
    threshold = 0
    for op,*qs in reversed(gates):
        t = 1<<qs[-1]
        controls = sum(1<<q for q in qs[:-1])
        u = np.zeros((d,d),dtype=np.int64)
        for j in range(d):
            if op=='H':
                u[j & ~t,j]=1
                u[j | t,j]=-1 if j&t else 1
            else:
                u[j^t if j&controls==controls else j,j]=1
        m = u.T@m@u
        if np.count_nonzero(m)==d and np.count_nonzero(m.diagonal())==d:
            f=(m.diagonal()<0).astype(np.int64)
            for bit in range(n):
                for j in range(d):
                    if j>>bit&1:
                        f[j]^=f[j^(1<<bit)]
            if all(not f[j] or j.bit_count()<=3 for j in range(d)):
                continue
        v = m.reshape(-1)
        # All Pauli overlaps by a Walsh transform for every displacement.
        w = v[labels[:,None]^labels[None,:]]*v[None,:]
        for b in range(2*n):
            view=w.reshape(-1,2,1<<b)
            a,c=view[:,0].copy(),view[:,1].copy()
            view[:,0]=a+c
            view[:,1]=a-c
        count=int(np.count_nonzero(np.abs(w)==v@v))
        assert count and count & (count-1)==0
        threshold=max(threshold,2*n-(count.bit_length()-1))
    return threshold


def extra_checks():
    rng = Random(92471)
    for n in range(1,7):
        for _ in range(8):
            f = {i for i in range(1<<n) if i.bit_count()<=3 and rng.randrange(2)}
            r = from_cubic(f,n,n)
            assert to_cubic(r,n)==f
            for x in range(1<<n):
                assert entry(r,n,x)==(-1)**sum((x & a)==a for a in f)
    print('48 cubic round trips and 1008 entries verified')
    hist=Counter()
    for it in range(160):
        n = 3 if it<120 else 4
        g=[]
        for _ in range(14):
            op=rng.choice(['H','H','X','CX','CCX','CCX'])
            g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        o=rng.randrange(n)
        p=reference(g,o)[0]
        low=brute_bound(g,o,n)
        hist[low]+=1
        for k in {0,3,low,max(0,low-1)}:
            assert evaluate(g,o,k)[0]==(p if k>=low else None)
        v,_=phase_components(g,o)
        assert v is None or v==p
    print('160 independent matrix checks, minimum k',hist)
    for f in [False,True]:
        for m in (3,5,7,131):
            g,o,_ = obstruction(m,f)
            q,w = phase_components(g,o)
            assert q==Fraction(3-2*f,4) and w==(3,)*m
            print('recovered',len(g),'gates',m,'blocks',q)
    for i in range(20):
        g=[('H',0),('H',1),('CCX',0,1,2)]
        for _ in range(6):
            op = rng.choice(['H','CX','CCX','X'])
            g.append((op,*rng.sample(range(3),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        p=reference(g,2)[0]
        h,o=couple(3,g,2)
        assert reference(h,o)[0]==phase_components(h,o)[0]==p,(g,p,reference(h,o)[0],phase_components(h,o))
    print('20 coupled small sources, all probabilities preserved')
    for f in (False,True):
        source=[('H',0),('H',1),('CCX',0,1,2)]+[('CX',2,j) for j in range(3,7)]+[('X',2)]*f
        g,o=couple(3,source,2)
        assert reference(g,o)[0]==Fraction(1+2*f,4)
        assert evaluate(g,o,3)[0] is None and phase_components(g,o,6)[0] is None
        print('combined abstention',len(g),'gates, p',reference(g,o)[0])


if __name__ == '__main__':
    extra_checks()
    local_checks()
    for flip in [False,True]:
        for m in [3,5,7]:
            g,o,cut=obstruction(m,flip)
            p=reference(g,o,max_states=1<<18)[0]
            assert p==Fraction(3-2*flip,4)
            assert not prefix_symmetries(g,o,0)[0][cut]
            v,d=evaluate(g,o,3)
            assert v is None
            print('obstruction',m,flip,'p',p,'forced cut',cut,'abstains at',d['failed_cut'])
        for m,t in [(1,1),(2,1),(1,2),(2,2),(4,3),(8,4),(12,5)]:
            g,o=layered(m,t,flip)
            q,stats=evaluate(g,o,0)
            assert q==Fraction(1+2*flip,4) and stats['B_to_A']>=t-1,(q,stats)
            if m*t<=4:
                assert q==reference(g,o)[0]
            print('layers',m,t,flip,'gates',len(g),'p',q,stats)
