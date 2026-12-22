"""R21: quadratic reservoirs and geometry-first integration.

An enlarged phase is useful only when a known extraction identity preserves
the original answer AND the introduced geometry eliminates real work.
Recover directions on which the cubic tensor vanishes (not necessarily
symmetries of the entire phase); integrate the resulting quadratic sector.
"""
from collections import defaultdict, Counter
from itertools import combinations
from random import Random
from time import perf_counter
from fractions import Fraction
from bqp_experiment_v5 import bitlist, substitute, binary_kernel, random_circuit, reference
from cancellation_geometry_v9 import gap, transform, mul
from cancellation_geometry_v16 import checkpoint, outcome, quadratic_gap
from cancellation_geometry_v17 import compact
from cancellation_geometry_v20 import solve, shifted_family, children
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import search

def radical(F,V):
    """All directions a for which T(a,.,.)=0; equivalently D_a F affine."""
    rows=defaultdict(int)
    for m in F:
        if m.bit_count()==3:
            for x in bitlist(m):rows[m^x]^=x
    return list(binary_kernel(rows.values(),V))

def echelon(K):
    B={}
    for a in K:
        while a:
            p=1<<(a.bit_length()-1)
            if p in B:a^=B[p]
            else:B[p]=a;break
    for p in sorted(B):
        for q in B:
            if q>p and B[q]&p:B[q]^=B[p]
    return B

def expose(F,V):
    """Invertible coordinate change with kernel vectors as basis columns.
    Pivot coordinates are disjoint from every other kernel vector.
    All cubic monomials on exposed directions vanish identically."""
    B=echelon(radical(F,V));U=sum(B)
    for x in bitlist(V&~U):
        repl={x}|{p for p,w in B.items() if w&x}
        if len(repl)>1:F=substitute(F,x,repl)
    assert all(not m&U for m in F if m.bit_count()==3)
    return F,U

def integrate(F,V,U):
    """Sum out exposed quadratic directions. Each pivot derivative is affine,
    so all substitutions are linear and the residual remains cubic.
    Prefer pivot pairs inside U, preserving outside degrees of freedom."""
    scale=0;stats=Counter()
    while U:
        x=next(bitlist(U));D={m^x for m in F if m&x}
        assert all(m.bit_count()<=1 for m in D)
        if not D:
            V^=x;U^=x;scale+=1;stats['free']+=1;continue
        if D=={0}:return frozenset(),0,0,stats|{'zero':1}
        y=min(D-{0},key=lambda y:(not bool(y&U),y))
        G=frozenset(m for m in F if not m&x)
        F=substitute(G,y,D-{y})
        V^=x|y;U&=V;scale+=1;stats['pairs']+=1
        assert all(not m&U for m in F if m.bit_count()==3)
    return F,V,1<<scale,stats

def reduce_sector(F,V):
    H,U=expose(F,V)
    G,W,s,st=integrate(H,V,U)
    st['radical']=U.bit_count()
    return G,W,s,st

def reservoir(F,n,pairs,seed):
    """Exact padded embedding, with deliberately hidden Gaussian sector.
    Add a*b+a*L(x)+b*M(x)+L(x)*M(x) for each pair.
    Sum over a,b is 2 independent of x; G(E)=2^pairs G(F).
    Apply random invertible linear shears that mix core and reservoir.
    The source core itself is unchanged up to the eventual reduction.
    """
    rng=Random(seed);E=F;V=(1<<(n+2*pairs))-1
    core=list(bitlist((1<<n)-1));aux=list(bitlist(V^((1<<n)-1)))
    for i in range(pairs):
        a,b=aux[2*i:2*i+2]
        L=frozenset(rng.sample(core,min(3,n)))
        M=frozenset(rng.sample(core,min(3,n)))
        E^={a|b};E^={a|x for x in L};E^={b|x for x in M};E^=mul(L,M)
    # Core shifts by auxiliary directions hide the cubic-free axes.
    for x in core:
        E=substitute(E,x,{x}|set(rng.sample(aux,min(2,len(aux)))))
    return E,V,1<<pairs

def select_bridge(F,V,cap=None):
    """Choose coordinate whose removal exposes the largest cubic radical.
    Both children have the same surviving cubic tensor; no gap oracle."""
    C=frozenset(m for m in F if m.bit_count()==3)
    order=sorted(bitlist(V),key=lambda x:(-sum(bool(x&m) for m in C),x))
    if cap is not None:order=order[:cap]
    if not order:return None
    best=None
    for x in order:
        K=radical(frozenset(m for m in C if not m&x),V^x)
        score=(len(K),-sum(bool(x&m) for m in C),-x)
        if best is None or score>best[0]:best=score,x
    return best[1],best[0][0]

def bridge(F,V):
    """One structural dissection, then integrate each entire quadratic sector."""
    x,k=select_bridge(F,V)
    out=[]
    for H in children(F,V,x):
        out.append(reduce_sector(H,V^x))
    return x,k,out

def eval_residuals(residuals,budget=64,lookahead=1):
    lo=hi=steps=0;stats=Counter()
    # Budget is shared across residuals, not per residual.
    for F,V,w,st in residuals:
        if not w:continue
        l,h,t,q,s,_=solve(F,V,max(0,budget-steps),'shift',5,lookahead,False)
        lo+=w*l;hi+=w*h;steps+=t;stats.update(s)
    return lo,hi,steps,stats

def tests():
    rng=Random(2102);checks=Counter()
    for n in range(1,10):
        V=(1<<n)-1;ts=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(35):
            F=frozenset(m for m in ts if rng.random()<.16)
            g=gap(F,V)
            H,W,s,st=reduce_sector(F,V)
            assert s*gap(H,W)==g
            checks['sector integration']+=1
            x,k,R=bridge(F,V)
            assert sum(s*gap(H,W) for H,W,s,_ in R)==g
            checks['bridge integration']+=1
            if n<=6:
                E,U,p=reservoir(F,n,2,rng.randrange(100000))
                assert gap(E,U)==p*g
                H,W,s,st=reduce_sector(E,U)
                assert s*gap(H,W)==p*g
                checks['reservoir embedding']+=1
    print('PASS',dict(checks),flush=True)

def defect_bench():
    for n,k in ((8,4),(10,6),(12,8),(12,10),(16,12),(20,16),(32,24),(48,32)):
        core,F=shifted_family(n,k,20020+n,True)
        V=(1<<(n+k))-1;start=perf_counter()
        x,r,R=bridge(F,V);dt=perf_counter()-start
        # Known generator gives an independent structural decomposition
        # using the actual selector; small core cases independently brute-check.
        actual=1<<(n+k-1)
        expected=[reduce_sector(H,V^actual) for H in children(F,V,actual)]
        print('DEFECT',n,k,'bits',n+k,'radical',len(radical(F,V)),
              'chosen',x.bit_length()-1,'planted',actual.bit_length()-1,
              'child radical',r,'remaining',[W.bit_count() for _,W,_,_ in R],
              'weights',[w for _,_,w,_ in R],'prep',round(dt,4),flush=True)
        if n<=16:
            a=sum(w*gap(H,W) for H,W,w,_ in R)
            b=sum(w*gap(H,W) for H,W,w,_ in expected)
            assert a==b
            if n+k<=16:assert a==gap(F,V)
            print('exact combined',a,flush=True)

def circuit_bench():
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(10,110,1612),(12,140,1613),(10,110,1402)):
        if seed in (1612,1613):
            g=[('H',q) for q in range(n)]+random_circuit(n,d,Random(seed))
            g += [('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
            out=n+3
        else:
            g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
            out=n
        p=reference(g,out)[0];f,v,den=checkpoint(g,out);root,_=ordered_tree(f,list(bitlist(v)))
        F,V,s,t,*_=search(f,v,list(bitlist(v)),steps=2,initial=root);den/=Fraction(2)**s
        F=compact(F,V);N=V.bit_count();V=(1<<N)-1;truth=(1-2*p)*den
        print('CIRCUIT',seed,'bits',N,'true p',float(p),flush=True)
        for mode in ('direct','sector','bridge','embed'):
            start=perf_counter();factor=1
            if mode=='direct':R=[(F,V,1,{})]
            elif mode=='sector':R=[reduce_sector(F,V)]
            elif mode=='bridge':
                H,W,w,st=reduce_sector(F,V)
                if not w or not W:R=[(H,W,w,st)]
                else:
                    _,r,R=bridge(H,W);R=[(A,B,w*c,z) for A,B,c,z in R]
            else:
                E,U,factor=reservoir(F,N,8,seed);R=[reduce_sector(E,U)]
            dt=perf_counter()-start
            lo,hi,steps,st=eval_residuals(R)
            assert lo<=truth*factor<=hi
            verdict,pl,ph=outcome(Fraction(lo+hi,2*factor),Fraction(hi-lo,2*factor),den)
            print(mode,'remaining',[W.bit_count() for _,W,_,_ in R],
                  'scales',[w for _,_,w,_ in R],
                  'radical',[st.get('radical',0) for *_,st in R],
                  'steps',steps,'decision',verdict,'interval',float(pl),float(ph),
                  'prep',round(dt,3),'total',round(perf_counter()-start,3),flush=True)

def structured_bench():
    """Combine R17 low-codimension core with R20 symmetry-breaking defect.
    Blind bridge discovery and Gaussian sector integration followed by
    low-codimension exact solver. Compare to explicitly undoing the
    generating coordinate change, not just the same reduction tree.
    """
    from cancellation_geometry_v17 import planted
    import cancellation_geometry_v18 as R18
    def finish(R):
        total=0;calls=0
        for H,W,w,_ in R:
            if not w:continue
            n=W.bit_count();HH=compact(H,W)
            A,kind=R18.discover(HH,n,3)
            if A is None:return None,calls
            data=R18.quadratic_fourier(HH,[],n,A,8)
            total+=w*data[0][0];calls+=1<<(n-len(A))
        return total,calls
    for n,k in ((12,8),(16,12),(24,16),(32,20),(40,24)):
        core,_=planted(n,2,21000+n);F=core;rng=Random(21000+k)
        V=(1<<(n+k))-1;xs=list(bitlist(V^((1<<n)-1)))
        for j,x in enumerate(xs):F=substitute(F,1<<j,{1<<j,x})
        Q=frozenset((1<<i)|(1<<j) for i,j in combinations(range(n),2) if rng.random()<.4)
        F^=frozenset(m|xs[-1] for m in Q)
        start=perf_counter();x,r,R=bridge(F,V);prep=perf_counter()-start
        val,work=finish(R);dt=perf_counter()-start
        # The generator's known inverse map provides a separate check.
        G=F
        for j,y in enumerate(xs):G=substitute(G,1<<j,{1<<j,y})
        A=V^xs[-1];U=sum(xs[:-1])
        other=[integrate(H,A,U) for H in children(G,V,xs[-1])]
        oracle,calls=finish(other)
        if val is not None and oracle is not None:assert val==oracle
        if n<=12:assert val==sum(w*gap(H,W) for H,W,w,_ in other)
        print('STRUCTURED',n+k,'chosen',x.bit_length()-1,'planted',xs[-1].bit_length()-1,
              'remaining',[W.bit_count() for _,W,_,_ in R],
              'gauss',work,'gap',val,'independent construction',oracle,'prep',round(prep,3),
              'total',round(dt,3),flush=True)

if __name__=='__main__':
    import sys
    if 'test' in sys.argv:tests()
    if 'defect' in sys.argv:defect_bench()
    if 'circuit' in sys.argv:circuit_bench()
    if 'structured' in sys.argv:structured_bench()
