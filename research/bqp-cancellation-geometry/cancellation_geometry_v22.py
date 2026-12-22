"""R22: non-coordinate defect windows, discovered from cubic slices.

A rank-two alternating matrix is the wedge of two covectors. If many
contractions share a covector L, propose the hyperplane L=0 as a cut.
Verify actual radical gain; no assumption that low rank implies a cut.
An optional lift makes a discovered covector into an explicit selector.
All signed-gap transforms are exact; bounded search is heuristic.
"""
from collections import Counter
from itertools import combinations
from random import Random
from time import perf_counter
from fractions import Fraction
from bqp_experiment_v5 import bitlist, substitute, random_circuit, reference
from cancellation_geometry_v9 import gap
from cancellation_geometry_v16 import checkpoint, outcome
from cancellation_geometry_v17 import compact, packed_tensor, contract, rows
from cancellation_geometry_v20 import children, solve, shifted_family
from cancellation_geometry_v21 import radical, reduce_sector, integrate, select_bridge, eval_residuals
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import search
import cancellation_geometry_v18 as R18

def rank2_space(q,n):
    """Return the three nonzero covectors spanning a rank-2 slice's rowspace.
    Verify every row, reject rank >=4; no numerical rank approximation."""
    if not q:return ()
    mask=(1<<n)-1
    i=((q&-q).bit_length()-1)//n
    a=(q>>(i*n))&mask
    j=(a&-a).bit_length()-1
    b=(q>>(j*n))&mask
    assert a and b and a!=b
    c=a^b
    for r in rows(q,n):
        if r not in (0,a,b,c):return ()
    return a,b,c

def proposals(F,n,pair_cap=12000,triple_cap=0):
    M=packed_tensor(F,n);C=Counter();queries=0;hits=0
    def probe(q):
        nonlocal queries,hits
        queries+=1
        S=rank2_space(q,n)
        if S:C.update(S);hits+=1
    for q in M:probe(q)
    # Deterministic order; pair cap limits work on large cases.
    for k,(i,j) in enumerate(combinations(range(n),2)):
        if k>=pair_cap:break
        probe(M[i]^M[j])
    if triple_cap:
        # Fixed seed reproducible sample, not an exhaustive search.
        rng=Random(n+22000)
        seen=set()
        for _ in range(triple_cap):
            t=tuple(sorted(rng.sample(range(n),3)))
            if t in seen:continue
            seen.add(t);i,j,k=t;probe(M[i]^M[j]^M[k])
    return C,queries,hits

def hyperplane(F,V,L):
    """Take the two affine restrictions L=0,1, by substituting one pivot.
    The pivot variable is not summed twice: each assignment has one image."""
    assert L and not L&~V
    p=L&-L;r=frozenset(bitlist(L^p))
    return [(substitute(F,p,r),V^p),
            (substitute(F,p,r^{0}),V^p)]

def score(F,V,L):
    # Cubic coefficient independent of constant branch.
    C=frozenset(m for m in F if m.bit_count()==3)
    H,W=hyperplane(C,V,L)[0]
    return len(radical(H,W)), -L.bit_count(), -L

def discover_window(F,V,top=16,triple_cap=0):
    # Work on compact coordinates; candidate row covectors are not vectors
    # specifying a direction of translation.
    n=V.bit_count();assert V==(1<<n)-1
    C,q,h=proposals(F,n,triple_cap=triple_cap)
    axis,k=select_bridge(F,V)
    candidates=[axis]+[a for a,_ in C.most_common(top) if a!=axis]
    L=max(candidates,key=lambda L:score(F,V,L))
    return L,score(F,V,L)[0],axis,k,q,h,C[L]

def dissect(F,V,L):
    return [reduce_sector(H,W) for H,W in hyperplane(F,V,L)]

def lift_window(F,V,L):
    """Make a discovered non-axis boundary explicit in a bigger phase.
    Write F=H+p*D for p the pivot coordinate; rewrite as
    F0+L*D where F0=H+(L+p)*D. Replace L by u and add t(u+L).
    Then signed sum of enlarged phase is 2*G(F).
    This changes the cubic support to an explicit selector; unlike inert
    quadratic padding it moves cubic edges, but does not promise speedup.
    """
    p=L&-L;u=1<<V.bit_length();t=u<<1
    F0,W=hyperplane(F,V,L)[0]
    D=frozenset(m^p for m in F if m&p)
    E=F0^frozenset(u|m for m in D)^frozenset(t|x for x in bitlist(L|u))
    return E,V|u|t,u,t

def lifted_dissect(F,V,L):
    E,W,u,t=lift_window(F,V,L)
    # The new selector is a physical coordinate; the multiplier fixes L=u.
    R=[]
    for H in children(E,W,u):
        G,Z,w,st=reduce_sector(H,W^u)
        R.append((G,Z,w,st))
    return R

def tests():
    rng=Random(2202);checks=Counter()
    for n in range(2,10):
        V=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(35):
            F=frozenset(m for m in terms if rng.random()<.2)
            truth=gap(F,V);L=rng.randrange(1,1<<n)
            R=dissect(F,V,L)
            assert sum(w*gap(H,W) for H,W,w,_ in R)==truth
            checks['hyperplane']+=1
            E,W,u,t=lift_window(F,V,L)
            assert gap(E,W)==2*truth
            R=lifted_dissect(F,V,L)
            assert sum(w*gap(H,W) for H,W,w,_ in R)==2*truth
            checks['lifted window']+=1
            for a in rng.sample(range(1,1<<n),min(6,(1<<n)-1)):
                q=contract(packed_tensor(F,n),a)
                from cancellation_geometry_v17 import matrix_rank
                assert bool(rank2_space(q,n))==(matrix_rank(q,n)==2)
                checks['rank2']+=1
    print('PASS',dict(checks),flush=True)

def scramble(F,n,k,seed):
    """Hide known selector covector by invertible shear, not by adding terms."""
    rng=Random(seed);p=1<<(n+k-1)
    a=set(rng.sample(list(bitlist((1<<n)-1)),min(n,5)))
    return substitute(F,p,{p}|a),p|sum(a)

def exact_small(R):
    return sum(w*gap(H,W) for H,W,w,_ in R)

def finish(R):
    """Use verified low-codimension quadratic subspaces when present."""
    total=work=0
    for H,W,w,_ in R:
        if not w:continue
        n=W.bit_count();F=compact(H,W);A,kind=R18.discover(F,n,3)
        if A is None:return None,work
        data=R18.quadratic_fourier(F,[],n,A,8)
        total+=w*data[0][0];work+=1<<(n-len(A))
    return total,work

def family(n,k,seed,structured=False):
    if not structured:
        _,F=shifted_family(n,k,seed,True)
    else:
        from cancellation_geometry_v17 import planted
        F,_=planted(n,2,seed);rng=Random(seed+1)
        for j in range(k):F=substitute(F,1<<j,{1<<j,1<<(n+j)})
        p=1<<(n+k-1)
        F^=frozenset(p|(1<<i)|(1<<j) for i,j in combinations(range(n),2) if rng.random()<.4)
    return scramble(F,n,k,seed+17)

def bench():
    for structured in (False,True):
        for n,k in ((8,4),(12,8),(16,12),(24,16),(32,24),(40,24)):
            F,L0=family(n,k,22020+n,structured);N=n+k;V=(1<<N)-1
            start=perf_counter();L,r,axis,a,q,h,votes=discover_window(F,V)
            prep=perf_counter()-start
            R=dissect(F,V,L);R0=dissect(F,V,L0);A=dissect(F,V,axis)
            E=lifted_dissect(F,V,L)
            print('FAMILY',structured,N,'axis radical',a,'window radical',r,
                  'known radical',score(F,V,L0)[0],'found',L==L0,'queries',q,'rank2',h,'votes',votes,
                  'axis sizes',[W.bit_count() for _,W,_,_ in A],
                  'window sizes',[W.bit_count() for _,W,_,_ in R],
                  'lifted sizes',[W.bit_count() for _,W,_,_ in E],
                  'prep',round(prep,4),flush=True)
            if n<=16 and max(W.bit_count() for _,W,_,_ in R)<=17:
                ans=exact_small(R);assert ans==exact_small(R0)==exact_small(E)//2
                if N<=16:assert ans==gap(F,V)
                print('brute residual truth',ans,flush=True)
            if structured:
                z,w=finish(R);zz,ww=finish(R0);e,ew=finish(E)
                if z is not None and zz is not None:assert z==zz
                if z is not None and e is not None:assert e==2*z
                print('EXACT',z,'gauss',w,'known',zz,'lifted',e,'lifted gauss',ew,flush=True)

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
        truth=(1-2*p)*den
        H,W,w,st=reduce_sector(F,V)
        if not w or not W:continue
        N=W.bit_count();F=compact(H,W);V=(1<<N)-1;den/=w;truth/=w
        start=perf_counter();L,r,axis,a,q,h,votes=discover_window(F,V)
        prep=perf_counter()-start
        print('CIRCUIT',seed,'after sector',N,'axis radical',a,'window radical',r,
              'form weight',L.bit_count(),'queries',q,'rank2',h,'votes',votes,'prep',round(prep,3),flush=True)
        for mode in ('axis','window','lift'):
            start=perf_counter();factor=2 if mode=='lift' else 1
            R=lifted_dissect(F,V,L) if mode=='lift' else dissect(F,V,axis if mode=='axis' else L)
            lo,hi,steps,st=eval_residuals(R)
            assert lo<=truth*factor<=hi
            decision,pl,ph=outcome(Fraction(lo+hi,2*factor),Fraction(hi-lo,2*factor),den)
            print(mode,'sizes',[Z.bit_count() for _,Z,_,_ in R],'steps',steps,
                  'decision',decision,'interval',float(pl),float(ph),'total',round(perf_counter()-start,3),flush=True)

def lowrank_space(q,n,cap=4):
    """All nonzero row-space covectors when rank<=cap, else none.
    Each alternating slice contributes at most 15 proposals at cap=4.
    """
    B={}
    for a in rows(q,n):
        while a:
            p=a.bit_length()-1
            if p in B:a^=B[p]
            else:
                B[p]=a
                if len(B)>cap:return ()
                break
    if not B:return ()
    out=[0]
    for a in B.values():out += [x^a for x in out]
    return out[1:]

def multi_proposals(F,n,top=10):
    M=packed_tensor(F,n);C=Counter();hits=Counter()
    for q in M+[M[i]^M[j] for i,j in combinations(range(n),2)]:
        S=lowrank_space(q,n,4)
        if S:C.update(S);hits[(len(S)+1).bit_length()-1]+=1
    return [L for L,_ in C.most_common(top)],hits

def restriction_pair(F,V,A,B):
    """Independent forms A,B; substitute one pivot in second form."""
    assert A!=B and A and B
    p=A&-A
    C=B^A if B&p else B
    assert C and not C&p
    for b,(H,W) in enumerate(hyperplane(F,V,A)):
        # On A=b, B=C+b if pivot present. Both branches summed so
        # exact branch labels irrelevant; no missing assignments.
        yield from hyperplane(H,W,C)

def joint_pick(F,V,top=10):
    C=frozenset(m for m in F if m.bit_count()==3)
    forms,hits=multi_proposals(C,V.bit_count(),top)
    if len(forms)<2:return None,hits,0
    best=None;checks=0
    for A,B in combinations(forms,2):
        # all four restrictions share degree-three tensor
        H,W=next(restriction_pair(C,V,A,B))
        k=len(radical(H,W));checks+=1
        s=(k,-A.bit_count()-B.bit_count(),-A,-B)
        if best is None or s>best[0]:best=s,(A,B)
    return best[1],hits,checks

def multi_tests():
    rng=Random(2203)
    count=0
    for n in range(3,9):
        V=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(20):
            F=frozenset(m for m in terms if rng.random()<.15)
            A,B=rng.sample(range(1,1<<n),2)
            R=[reduce_sector(H,W) for H,W in restriction_pair(F,V,A,B)]
            assert exact_small(R)==gap(F,V);count+=1
    print('PASS joint restriction',count,flush=True)

def multi_family(n,k,seed):
    from cancellation_geometry_v17 import planted
    F,_=planted(n,2,seed);rng=Random(seed+1)
    for j in range(k):F=substitute(F,1<<j,{1<<j,1<<(n+j)})
    ps=[1<<(n+k-1),1<<(n+k-2)]
    for p in ps:
        F^=frozenset(p|(1<<i)|(1<<j) for i,j in combinations(range(n),2) if rng.random()<.4)
    L=[]
    for p in ps:
        a=set(rng.sample(list(bitlist((1<<n)-1)),min(n,4)))
        F=substitute(F,p,{p}|a);L.append(p|sum(a))
    return F,L

def multi_bench():
    for n,k in ((10,6),(16,12),(24,16),(32,24)):
        F,L=multi_family(n,k,22090+n);N=n+k;V=(1<<N)-1
        start=perf_counter();AB,hits,checks=joint_pick(F,V)
        dt=perf_counter()-start
        if AB is None:
            print('DOUBLE',N,'no candidate',flush=True);continue
        A,B=AB;known=set(L+[L[0]^L[1]]);found=A in known and B in known
        R=[reduce_sector(H,W) for H,W in restriction_pair(F,V,A,B)]
        K=[reduce_sector(H,W) for H,W in restriction_pair(F,V,*L)]
        val,work=finish(R);truth,w=finish(K)
        if val is not None and truth is not None:assert val==truth
        if n<=16:assert exact_small(R)==exact_small(K)
        print('DOUBLE',N,'same span',found,'hits',dict(hits),'checks',checks,
              'sizes',[W.bit_count() for _,W,_,_ in R],
              'known sizes',[W.bit_count() for _,W,_,_ in K],
              'gap',val,'gauss',work,'known',truth,'prep',round(dt,3),flush=True)

def controls():
    for n in (16,24,32):
        rng=Random(22100+n);V=(1<<n)-1
        F=frozenset(sum(1<<i for i in a) for a in combinations(range(n),3) if rng.random()<.4)
        L,r,A,a,q,h,votes=discover_window(F,V)
        AB,hits,checks=joint_pick(F,V)
        print('RANDOM',n,'initial radical',len(radical(F,V)),'axis',a,'window',r,
              'rank2 hits',h,'rank4 hits',dict(hits),'joint available',AB is not None,flush=True)

def circuit_joint():
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(10,110,1612),(12,140,1613)):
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
        N=W.bit_count();F=compact(H,W);V=(1<<N)-1;den/=w
        truth=(1-2*p)*den
        start=perf_counter();AB,hits,checks=joint_pick(F,V);prep=perf_counter()-start
        if AB is None:continue
        # Fair comparison: two successive best coordinate windows,
        # no sector integration until both windows have been selected.
        a,_=select_bridge(F,V)
        H,W=hyperplane(F,V,a)[0]
        b,_=select_bridge(H,W)
        for mode,pair in [('two axes',(a,b)),('joint',AB)]:
            start=perf_counter()
            R=[reduce_sector(H,W) for H,W in restriction_pair(F,V,*pair)]
            l,h,steps,st=eval_residuals(R)
            assert l<=truth<=h
            dec,pl,ph=outcome(Fraction(l+h,2),Fraction(h-l,2),den)
            print('JOINT CIRCUIT',seed,mode,'weights',[x.bit_count() for x in pair],
                  'sizes',[W.bit_count() for _,W,_,_ in R],'steps',steps,'decision',dec,
                  'interval',float(pl),float(ph),'prep joint',round(prep,3),
                  'solve',round(perf_counter()-start,3),flush=True)

if __name__=='__main__':
    import sys
    if 'test' in sys.argv:tests()
    if 'bench' in sys.argv:bench()
    if 'circuit' in sys.argv:circuit_bench()
    if 'multi' in sys.argv:multi_tests();multi_bench();controls()
    if 'joint' in sys.argv:circuit_joint()
