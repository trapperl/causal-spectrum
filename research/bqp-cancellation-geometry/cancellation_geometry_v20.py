"""R20: signed quotient of conditional residuals under affine translations.

All arithmetic exact. For cubic F, the quadratic part of D_a F is linear
in a. Quotient this image, then quotient the linear part by translations
in its kernel. The resulting representative is canonical under translation
up to a sign. A sign-reversing stabilizer proves zero without enumeration.
Merge pending residuals before computing a bound or evaluating a gap.
This is a restricted equivalence relation, not an arbitrary GL(n) solver.
"""
from collections import defaultdict, Counter
from itertools import combinations
from random import Random
from time import perf_counter
from fractions import Fraction
from heapq import heappush, heappop
from bqp_experiment_v5 import bitlist, substitute, binary_kernel, random_circuit, reference
from cancellation_geometry_v9 import gap, transform
from cancellation_geometry_v16 import derivative, quadratic_gap, correlation_bound, chosen_directions, checkpoint, outcome
from cancellation_geometry_v17 import compact
from cancellation_geometry_v19 import canonical_permutation
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import search
import cancellation_geometry_v18 as R18

def translation(f,a):
    return f ^ derivative(f,a)

def image_basis(columns):
    """XOR elimination on sparse monomial sets, tracking preimages and kernel."""
    B={};K=[]
    for col,a in columns:
        x=set(col)
        while x:
            p=max(x)
            if p in B:
                b,w=B[p];x^=b;a^=w
            else:
                B[p]=(x,a);break
        else:
            K.append(a)
    return B,K

def quotient(s,B):
    s=set(s);a=0
    for p in sorted(B,reverse=True):
        if p in s:
            b,w=B[p];s^=b;a^=w
    return frozenset(s),a

class Orbit:
    """Same cubic tensor -> share the quadratic-translation elimination."""
    def __init__(self,n,C):
        self.n=n;self.C=C
        rows=defaultdict(set)
        for m in C:
            for x in bitlist(m):rows[x].add(m^x)
        self.B,self.K=image_basis((rows[x],x) for x in bitlist((1<<n)-1))
        self.linear_cache={}
    def canonical(self,F):
        q=frozenset(m for m in F if m.bit_count()==2)
        q0,a=quotient(q,self.B)
        G=translation(F,a)
        assert frozenset(m for m in G if m.bit_count()==2)==q0
        if q0 not in self.linear_cache:
            # D_b(C+q0) has degree <=1 for b in K.
            H=self.C|q0
            cols=[]
            for b in self.K:
                d=derivative(H,b)
                assert all(m.bit_count()<=1 for m in d)
                cols.append((d-{0},b))
            self.linear_cache[q0]=image_basis(cols)
        B,K=self.linear_cache[q0]
        l=frozenset(m for m in G if m.bit_count()==1)
        l0,b=quotient(l,B)
        G=translation(G,b)
        assert G-{0}==self.C|q0|l0
        # Remaining translations preserve all nonconstant coefficients.
        # Their constant derivatives form a character; a basis suffices.
        for w in K:
            if sum(m&w==m for m in G-{0})&1:
                return G-{0},0,a^b
        return G-{0},-1 if 0 in G else 1,a^b

class Canonical:
    def __init__(self,mode):
        self.mode=mode;self.orbits={};self.stats=Counter()
    def key(self,f,v):
        n=v.bit_count();F=compact(f,v)
        if self.mode=='perm':
            P=canonical_permutation(F,[],n)
            F=frozenset(sum(P[x] for x in bitlist(m)) for m in F)
        if self.mode in ('shift','perm','quotient'):
            C=frozenset(m for m in F if m.bit_count()==3)
            k=n,C
            if k not in self.orbits:self.orbits[k]=Orbit(n,C)
            O=self.orbits[k];G,sign,a=O.canonical(F)
            self.stats['translated']+=bool(a)
            self.stats['zero stabilizer']+=sign==0
            if self.mode=='quotient' and sign:
                # Remaining kernel acts trivially on G, not merely on its
                # cubic part. Choose a coordinate transversal of the orbits.
                q=frozenset(m for m in G if m.bit_count()==2)
                _,K=O.linear_cache[q]
                pivots={}
                for w in K:
                    while w:
                        b=1<<(w.bit_length()-1)
                        if b in pivots:w^=pivots[b]
                        else:pivots[b]=w;break
                mask=sum(pivots)
                if mask:
                    self.stats['dimensions removed']+=len(K)
                    assert len(pivots)==len(K)
                    G=compact(frozenset(m for m in G if not m&mask),((1<<n)-1)^mask)
                    k,w=self.key(G,(1<<(n-len(K)))-1)
                    return k,sign*w*(1<<len(K))
        else:G,sign=F-{0},-1 if 0 in F else 1
        return (n,G),sign

def children(F,V,x):
    return frozenset(m for m in F if not m&x),substitute(F,x,{0})

def solve(f,v,budget=64,mode='shift',block_cap=5,lookahead=1,stop_sign=True):
    """Certified interval for G(f). Pending states keyed by canonical residual.
    Maintain known + sum(weight_i G(F_i)), and radius=sum |weight_i| bound_i.
    Test bounded candidate splits by aggregate bound after signed merging.
    No exponential precomputation; budget counts committed expansions.
    """
    canon=Canonical(mode);stats=Counter();known=0;radius=0
    pending={};memo={};heap=[];serial=0
    def normalize(F,V):
        stats['normalizations']+=1
        F,V,s,_,_=transform(F,V,'axis')
        key,sgn=canon.key(F,V)
        return key,sgn*(1<<s)
    def describe(key):
        if key in memo:
            stats['descriptor hits']+=1;return memo[key]
        n,F=key;V=(1<<n)-1
        if max(map(int.bit_count,F),default=0)<=2:
            val=quadratic_gap(F,V);b=0;stats['quadratic']+=1
        else:
            z=R18.local(F,R18.Node(V,()),1<<block_cap,min_size=0) if block_cap and n<=40 else None
            if z is not None:
                tab,meta=z;val=tab.get(0,(0,0))[0];b=0
                stats['blocks']+=1;stats['gauss']+=meta[-1]
            else:
                val=0;b=correlation_bound(F,V,chosen_directions(F,V,2))
                stats['bounds']+=1
        memo[key]=val,b
        return val,b
    def add(key,w):
        nonlocal known,radius,serial
        if not w:return
        val,b=describe(key)
        if not b:known+=w*val;return
        old=pending.get(key,(0,0))[0];new=old+w
        if old:
            stats['merges']+=1
            stats['cancelled mass']+=abs(old)+abs(w)-abs(new)
        radius+=(abs(new)-abs(old))*b
        if new:
            serial+=1;pending[key]=new,serial
            heappush(heap,(-abs(new)*b,serial,key))
        else:pending.pop(key,None)
    key,w=normalize(f,v);add(key,w)
    lo,hi=known-radius,known+radius;trace=[hi-lo]
    steps=0
    while pending and steps<budget and (not stop_sign or lo<=0<=hi):
        while heap:
            _,s,key=heappop(heap)
            if key in pending and pending[key][1]==s:break
        w,_=pending.pop(key);oldb=describe(key)[1];radius-=abs(w)*oldb
        n,F=key;V=(1<<n)-1
        best=None
        for x in chosen_directions(F,V,lookahead):
            terms=defaultdict(int)
            for child in children(F,V,x):
                k,a=normalize(child,V^x)
                if a:terms[k]+=w*a
            delta=0;count=0
            for k,a in terms.items():
                if not a:continue
                b=describe(k)[1];old=pending.get(k,(0,0))[0]
                delta+=(abs(old+a)-abs(old))*b
                count+=bool(b and old+a)
            score=(delta,count,x)
            if best is None or score<best[0]:best=score,terms
        _,terms=best
        stats['sibling cancellations']+=sum(a==0 for a in terms.values())
        for k,a in terms.items():add(k,a)
        steps+=1
        stats['peak']=max(stats['peak'],len(pending))
        lo=max(lo,known-radius);hi=min(hi,known+radius);assert lo<=hi
        if steps%8==0:trace.append(hi-lo)
    if steps%8:trace.append(hi-lo)
    stats.update(canon.stats)
    stats['distinct']=len(memo);stats['orbits']=len(canon.orbits)
    return lo,hi,steps,len(pending),stats,trace

def tests():
    rng=Random(2002);checks=Counter()
    for n in range(1,10):
        V=(1<<n)-1;ts=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(35):
            F=frozenset(m for m in ts if rng.random()<.18)
            H=translation(F,rng.randrange(1<<n))
            C=Canonical('shift')
            k,s=C.key(F,V);kk,t=C.key(H,V)
            assert k==kk
            assert gap(F,V)==gap(H,V)==s*gap(k[1],V)==t*gap(kk[1],V)
            assert (s==0)==(t==0)
            for mode in ('shift','quotient'):
                D=Canonical(mode)
                i,w=D.key(F,V);j,b=D.key(H^ {0},V)
                assert i==j and w==-b
                l,P=i
                assert w*gap(P,(1<<l)-1)==gap(F,V)
                checks['signed quotient']+=1
            checks['translation orbit']+=1
            for mode in ('raw','shift','perm','quotient'):
                lo,hi,*_=solve(F,V,8,mode,0,2,False)
                truth=gap(F,V)
                assert lo<=truth<=hi
                lo,hi,*_=solve(F,V,1024,mode,0,1,False)
                assert lo==hi==truth
                checks['certified and exact']+=1
    print('PASS',dict(checks),flush=True)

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
        target=(1-2*p)*den
        print('CIRCUIT',seed,'bits',V.bit_count(),'p',float(p),flush=True)
        for mode,k,a in [('raw',0,1),('shift',0,1),('raw',5,1),('shift',5,1),('raw',5,3),('shift',5,3),('quotient',5,1)]:
            start=perf_counter();lo,hi,steps,q,st,trace=solve(F,V,64,mode,k,a)
            assert lo<=target<=hi
            verdict,pl,ph=outcome(Fraction(lo+hi,2),Fraction(hi-lo,2),den)
            print(mode,k,a,'steps',steps,'queue',q,'interval',float(pl),float(ph),'decision',verdict,
                  'normalized width',float(Fraction(hi-lo,den)),dict(st),'sec',round(perf_counter()-start,3),flush=True)

def layer_quotient(F,n,selectors,mode):
    """Same prescribed selectors in both modes. No axis reduction, so the
    effect of translation quotient alone is isolated. Compacting preserves
    coordinate order; the high bits are selectors, not permuted.
    """
    C=Canonical(mode)
    # All states stored in remaining coordinates, with signed multiplicity.
    k,w=C.key(F,(1<<n)-1);states={k:w} if w else {}
    counts=[len(states)];transitions=0
    for _ in range(selectors):
        next_states=defaultdict(int)
        for (m,G),w in states.items():
            x=1<<(m-1);V=x-1
            for H in children(G,V|x,x):
                k,a=C.key(H,V);next_states[k]+=w*a;transitions+=1
        states={k:w for k,w in next_states.items() if w}
        counts.append(len(states))
    return states,counts,transitions,C.stats

def shifted_family(core,k,seed,defect=False):
    """F(y,x)=G(y+A x) plus optional x-controlled unrelated quadratic.
    A columns are independent unit axes. Raw conditional phases differ
    while G is dense. This deliberately plants translation equivalence.
    """
    rng=Random(seed);V=(1<<core)-1
    terms=[sum(1<<i for i in a) for d in (1,2,3)
           for a in combinations(range(core),d)]
    G=frozenset(m for m in terms if rng.random()<.25)
    F=G
    for i in range(k):F=substitute(F,1<<i,{1<<i,1<<(core+i)})
    if defect:
        # A random independent quadratic perturbs just the top selector.
        x=1<<(core+k-1)
        F^=frozenset(m|x for m in terms if m.bit_count()==2 and rng.random()<.4)
    return G,F

def layer_bench():
    for core,k in ((8,4),(10,6),(12,8),(12,10),(16,12)):
        for defect in (False,True):
            G,F=shifted_family(core,k,20020+core,defect)
            print('FAMILY',core,k,'defect',defect,'terms',len(F),flush=True)
            ans={}
            for mode in ('raw','shift'):
                start=perf_counter();states,counts,trans,st=layer_quotient(F,core+k,k,mode)
                # Evaluate independent brute truth on small families only.
                # For larger ones, compare full residual dictionaries by
                # separately canonicalizing the raw terminal states.
                C=Canonical('shift');canonical=defaultdict(int)
                for (n,H),w in states.items():
                    key,a=C.key(H,(1<<n)-1);canonical[key]+=w*a
                ans[mode]={key:w for key,w in canonical.items() if w}
                print(mode,'counts',counts,'transitions',trans,
                      'terminal',len(states),'sec',round(perf_counter()-start,3),flush=True)
            assert ans['raw']==ans['shift']
            if core+k<=16:
                total=sum(w*gap(H,(1<<n)-1) for (n,H),w in ans['shift'].items())
                assert total==gap(F,(1<<(core+k))-1)
            start=perf_counter()
            key,w=Canonical('quotient').key(F,(1<<(core+k))-1)
            n,H=key;dt=perf_counter()-start
            print('direct quotient','remaining',n,'factor',w,'sec',round(dt,3),flush=True)
            if not defect:
                assert n<=core
                if core<=16:assert w*gap(H,(1<<n)-1)==(1<<k)*gap(G,(1<<core)-1)
                key,a=Canonical('shift').key(G,(1<<core)-1)
                assert ans['shift']==({key:a*(1<<k)} if a else {})

if __name__=='__main__':
    import sys
    if 'test' in sys.argv:tests()
    if 'circuit' in sys.argv:circuit_bench()
    if 'layer' in sys.argv:layer_bench()
