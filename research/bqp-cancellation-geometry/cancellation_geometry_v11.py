"""R11: symmetric rank bridges and width-aware local cancellation.
Exact signed-gap identities; bounded heuristics, not a general BQP algorithm.
"""
from collections import defaultdict,Counter
from itertools import combinations
from random import Random
from fractions import Fraction
from time import perf_counter
from bqp_experiment_v5 import bitlist, decision_polynomial, random_circuit, reference
from cancellation_geometry_v6 import dense_family, ring_oracle, exact_from_residues, product_lift
from cancellation_geometry_v7 import cross_rank, profile
from cancellation_geometry_v9 import gap,mul,occs,axis_options,transform,rank
from cancellation_geometry_v10 import collective_rows,collective_columns,independent,trim
from cancellation_geometry_v8 import stress
from bqp_modular_experiment import elimination_order,mod_gap,primes

def decompose(f,cut):
    """Cross ANF matrix M=AB over GF(2), with sparse monomial row/columns."""
    rows=defaultdict(set);local=set()
    for m in f:
        a=m&cut;b=m^a
        if a and b:rows[a].add(b)
        else:local.add(m)
    pivots={};basis=[];coeff=[]
    for a,bs in sorted(rows.items()):
        row=set(bs)
        while row:
            p=max(row)
            if p in pivots:
                i=pivots[p];row^=basis[i];coeff[i].add(a)
            else:
                pivots[p]=len(basis);basis.append(row);coeff.append({a});break
    return frozenset(local),list(zip(map(frozenset,coeff),map(frozenset,basis)))

def bridge(f,v,cut):
    """For cross phase A*B: sum_{s,t}(-1)^(s*t+s*A+t*B)=2*(-1)^(A*B).
    Each factor has degree <=2 when f is cubic, so the lifted phase is cubic.
    G(lifted)=2^r G(f)."""
    local,pairs=decompose(f,cut);out=set(local);V=v
    for a,b in pairs:
        s=1<<V.bit_length();t=s<<1;V|=s|t
        out.add(s|t)
        out.update(s|m for m in a);out.update(t|m for m in b)
    return frozenset(out),V,len(pairs)

def fast_order(f,v):
    """Exact same min-fill ordering as R6, using bitset neighborhoods.
    Cost proxy includes the sum of largest-factor entry counts per step."""
    adj={x:0 for x in bitlist(v)}
    for m in f:
        for a in bitlist(m):adj[a]|=m^a
    live=v;order=[];width=work=0
    while live:
        def score(x):
            ns=adj[x]&live
            missing=sum((ns&~(adj[y]|y)).bit_count() for y in bitlist(ns))//2
            return missing,ns.bit_count(),x
        x=min(bitlist(live),key=score);ns=adj[x]&live
        live^=x;order.append(x)
        w=1+ns.bit_count();width=max(width,w);work+=1<<w
        for y in bitlist(ns):adj[y]|=ns^y
    return order,width,work

def exact(f,v,s,h):
    """Return restored circuit output probability by exact CRT."""
    order,w,_=fast_order(f,v)
    if w>23:return None
    bound=1<<max(0,h//2-s);r=0;M=1
    for p in primes():
        g=mod_gap(f,v,order,p)
        r+=M*((g-r)*pow(M,-1,p)%p);M*=p
        if M>2*bound:
            a=r if r<=bound else r-M
            assert abs(a)<=bound
            return Fraction(1,2)-Fraction(a)*Fraction(2)**(s-h//2-1)
    raise RuntimeError('primes exhausted')

def hot_cuts(f,v,count=5):
    bits=list(bitlist(v));p=profile(f,bits);cut=0;scores=[]
    for a,r in zip(bits,p[1:]):
        cut|=a;scores.append((r,cut))
    hot=[]
    for r,c in sorted(scores,reverse=True):
        if r and all((c^d).bit_count()>=max(3,len(bits)//12) for d in hot):hot.append(c)
        if len(hot)>=count:break
    return hot

def cut_candidates(f,v):
    """Chronological bottlenecks, balanced intervals, and repeated cubic supports."""
    bits=list(bitlist(v));n=len(bits);cuts=set(hot_cuts(f,v,8))
    for i in range(1,8):
        cut=sum(bits[:n*i//8])
        if cut and cut!=v:cuts.add(cut)
    # Detect equal quadratic derivative supports (e.g. shared group parity).
    groups=defaultdict(int)
    for x,terms in occs(f).items():
        sig=frozenset(m^x for m in terms if m.bit_count()==3)
        if sig:groups[sig]|=x
    for sig,c in groups.items():
        if c.bit_count()>1:cuts.add(c)
    # R6's local rings perturb exact equality: overlap of quadratic support.
    from cancellation_geometry_v6 import candidates
    parents={a:a for a in bits}
    def root(a):
        while parents[a]!=a:a=parents[a]
        return a
    for _,a,b,_ in candidates(f,v):parents[root(a)]=root(b)
    clusters=defaultdict(int)
    for a in bits:clusters[root(a)]|=a
    cuts.update(c for c in clusters.values() if 1<c.bit_count()<n)
    return sorted(cuts)

def bridge_options(f,v,limit=8):
    """Expansion is allowed only on promising rank-vs-edge cuts.
    Return a bounded shortlist, not an exponential search over cuts."""
    options=[]
    for cut in cut_candidates(f,v):
        _,pairs=decompose(f,cut);r=len(pairs)
        if not r or r>24:continue
        before=sum(bool(m&cut) and bool(m&~cut) for m in f)
        after=sum(1+len(a)+len(b) for a,b in pairs)
        if after>=before:continue
        F,V,k=bridge(f,v,cut)
        options.append((after-before,r,cut,F,V,-k))
    for _,r,cut,F,V,k in sorted(options,key=lambda a:a[:3])[:limit]:
        yield F,V,k,('bridge',r)

def bridge_search(f,v,max_steps=4):
    s=0;history=[]
    for _ in range(max_steps):
        _,w,work=fast_order(f,v)
        score=(w,work)
        candidates=[]
        for F,V,k,meta in bridge_options(f,v):
            _,ww,wwork=fast_order(F,V)
            candidates.append(((ww,wwork),len(F),F,V,k,meta))
        if not candidates:break
        key,_,F,V,k,meta=min(candidates,key=lambda a:a[:2])
        if key>=score:break
        f,v,s=F,V,s+k
        history.append((f,v,s,meta,key))
    return f,v,s,history

def selective_expansions(f,v,max_steps=3):
    """Try individual occupied-slot expansions, even if term count increases.
    Evaluate exact min-fill proxy before committing. Rank-one subblocks
    can be useful even if the whole separator is full rank."""
    s=0;history=[]
    for _ in range(max_steps):
        _,w,work=fast_order(f,v);baseline=(w,work)
        candidates=[];seen=set()
        # Product lifts: independent of whole-cut rank.
        counts=Counter(a|b for m in f if m.bit_count()==3
                       for a,b in combinations(bitlist(m),2))
        for pair,num in counts.most_common(16):
            if num<2:break
            F,V=product_lift(f,v,pair)
            candidates.append((F,V,-1,('product',num)))
        # Partial rank bridges on the most promising cuts.
        factors=[]
        for cut in hot_cuts(f,v,5):
            _,blocks=decompose(f,cut)
            for a,b in blocks:
                if min(len(a),len(b))<2:continue
                key=frozenset((a,b))
                if key in seen:continue
                seen.add(key);p=mul(a,b);delta=len(p)-2*len(p&f)
                if delta+len(a)+len(b)+1>4:continue
                factors.append((delta+len(a)+len(b)+1,a,b))
        for _,a,b in sorted(factors,key=lambda c:c[0])[:8]:
            x=1<<v.bit_length();y=x<<1
            F=f^mul(a,b)^{x|y}^frozenset(x|m for m in a)^frozenset(y|m for m in b)
            candidates.append((F,v|x|y,-1,('partial',len(a)*len(b))))
        if not candidates:break
        scored=[]
        for F,V,k,meta in candidates:
            _,ww,wwork=fast_order(F,V)
            scored.append(((ww,wwork),F,V,k,meta))
        key,F,V,k,meta=min(scored,key=lambda a:a[0])
        if key>=baseline:break
        f,v,s=F,V,s+k;history.append((f,v,s,meta,key))
    return f,v,s,history

def masks(f,v):
    """Local independent multiplier blocks, plus global options."""
    bits=list(bitlist(v));n=len(bits)
    result={independent(f,v,m) for m in (0,1,2)}
    for m in (0,2):
        X=independent(f,v,m)
        for size in (16,32):
            for start in range(0,n,size//2):
                Y=X&sum(bits[start:start+size])
                if Y.bit_count()>=2:result.add(Y)
    return sorted(result)

def choose_local(f,v,mode='mixed'):
    """Score cheap candidate batches at selected high-rank cuts, then use
    exact min-fill width on a bounded shortlist. Width can remain flat while
    work falls; no move accepted solely because the number of bits shrinks."""
    cuts=hot_cuts(f,v,5);base=tuple(cross_rank(f,c) for c in cuts)
    def cheap(F,V):
        rr=[cross_rank(F,c&V) for c in cuts]
        return max(rr,default=0),sum(rr),len(F)+V.bit_count()
    opts=[]
    # Cheap size-based axis proposals, plus candidates involving bottleneck cuts.
    axes=list(axis_options(f,v,occs(f)))
    axes.sort(key=lambda a:a[0])
    selected=axes[:10]
    for c in cuts:
        selected+= [a for a in axes if bool(a[0][1]&c)!=bool(a[0][2]&c)][:3]
    seen=set()
    for (_,x,y),removed,add in selected:
        if (x,y) in seen:continue
        seen.add((x,y))
        F=(f-removed)^add;V=v^x^y
        opts.append((cheap(F,V),F,V,1,('axis',1)))
    if mode!='axis':
        for X in masks(f,v):
            F,V,k,meta=collective_rows(f,v,X)
            if meta.get('zero'):return F,V,0,('zero',0)
            if k<=1 or len(F)>len(f)*1.25+8:continue
            opts.append((cheap(F,V),F,V,k,('batch',k)))
        # Column batches only on the global independent blocks: more expensive.
        for X in {independent(f,v,m) for m in (0,2)}:
            F,V,k,meta=collective_columns(f,v,X)
            if k<2 or max(map(int.bit_count,F),default=0)>3 or len(F)>len(f)*1.25+8:continue
            opts.append((cheap(F,V),F,V,k,('rotation',k)))
    if not opts:return None
    opts.sort(key=lambda a:a[0])
    shortlist=opts[:4]
    # Always compare ordinary and collective alternatives if available.
    for kind in ('axis','batch','rotation'):
        a=next((a for a in opts if a[-1][0]==kind),None)
        if a is not None and a not in shortlist:shortlist.append(a)
    scored=[]
    for rr,F,V,k,meta in shortlist:
        F,V,free=trim(F,V);k+=free
        _,w,work=fast_order(F,V)
        scored.append(((w,work,*rr),F,V,k,meta))
    _,F,V,k,meta=min(scored,key=lambda a:a[0])
    return F,V,k,meta

def local_search(f,v,mode='mixed',steps=12):
    """Bounded width-aware search. Keep best intermediate; permit at most
    two consecutive nonimproving steps to escape greedy plateaus."""
    f,v,s=trim(f,v);_,w,work=fast_order(f,v)
    best=(w,work);beststate=(f,v,s);history=[];stale=0
    for _ in range(steps):
        if not v:break
        a=choose_local(f,v,mode)
        if a is None:break
        F,V,k,meta=a;s+=k;f,v=F,V
        _,w,work=fast_order(f,v);history.append((f,v,s,meta,(w,work)))
        if (w,work)<best:
            best=(w,work);beststate=(f,v,s);stale=0
        else:stale+=1
        if stale>=2:break
    return *beststate,history

def test():
    rng=Random(1111);checks=Counter()
    for n in range(2,9):
        v=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(30):
            f=frozenset(m for m in terms if rng.random()<.16)
            cut=sum(x for x in bitlist(v) if rng.randrange(2))
            local,pairs=decompose(f,cut)
            re=local
            for a,b in pairs:re^=mul(a,b)
            assert re==f and len(pairs)==cross_rank(f,cut);checks['factorization']+=1
            a,w,_=fast_order(f,v);b,ww=elimination_order(f,v,100)
            assert (a,w)==(b,ww);checks['order']+=1
            if n<=6:
                F,V,k=bridge(f,v,cut)
                assert gap(F,V)==gap(f,v)<<k;checks['bridge']+=1
            F,V,s,H=local_search(f,v,steps=4)
            assert Fraction(gap(F,V))*Fraction(2)**s==gap(f,v);checks['local']+=1
            if n<=6:
                F,V,s,H=selective_expansions(f,v,max_steps=2)
                assert Fraction(gap(F,V))*Fraction(2)**s==gap(f,v);checks['selective']+=1
    print('PASS',dict(checks),flush=True)

def structured():
    for k in (4,8,16,24,32):
        f,v=dense_family(k);t=perf_counter()
        _,w,work=fast_order(f,v)
        F,V,s,H=bridge_search(f,v)
        _,ww,wwork=fast_order(F,V)
        g,_,_=exact_from_residues(F,V,scale=-s,max_width=24,
                                    bit_bound=v.bit_count()) if ww<=24 else (None,0,0)
        if g is not None:assert g==ring_oracle(k)
        print('dense','bits',v.bit_count(),'->',V.bit_count(),'terms',len(f),'->',len(F),
              'width',w,'->',ww,'work proxy',work,'->',wwork,
              'bridges',[a[3] for a in H],'verified',g is not None,
              'sec',round(perf_counter()-t,3),flush=True)

def benchmark():
    cases=[(12,140,913),(12,140,914),(16,230,912),(16,230,913),(16,230,914),
           (16,270,2027),(16,230,1111),(16,230,1112)]
    for n,d,seed in cases:
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        f,v,h=decision_polynomial(g,n);truth=reference(g,n)[0]
        _,w,work=fast_order(f,v)
        print('case',n+1,seed,'initial',v.bit_count(),len(f),'width',w,'rank',rank(f,v),flush=True)
        t=perf_counter();F,V,s,H,C=transform(f,v,'axis')
        checkpoints=[(f,v,0)]+[a for i,a in enumerate(H) if i%10==9 or i==len(H)-1]
        base=min(checkpoints,key=lambda a:fast_order(*a[:2])[1:])
        prep=perf_counter()-t
        for mode in ('axis-baseline','local-axis','local-mixed','bridge'):
            t=perf_counter();A,B,S=base;hist=[]
            if mode=='local-axis' or mode=='local-mixed':
                A,B,k,hist=local_search(A,B,'axis' if mode=='local-axis' else 'mixed',steps=6);S+=k
            elif mode=='bridge':
                A,B,k,hist=bridge_search(A,B,2);S+=k
            prep1=perf_counter()-t+prep;_,ww,wwork=fast_order(A,B);rr=rank(A,B)
            t=perf_counter();p=exact(A,B,S,h);dt=perf_counter()-t
            if p is not None:assert p==truth
            print(' ',mode,'bits',B.bit_count(),'terms',len(A),'width',ww,'rank',rr,
                  'work',wwork,'moves',[a[3] for a in hist],'prep',round(prep1,3),
                  'solve',round(dt,3),'verified',p is not None,flush=True)

def additional():
    from cancellation_geometry_v10 import scramble
    for k in (8,16,24):
        f,v=dense_family(k);f,_=scramble(f,v,1110+k)
        t=perf_counter();_,w,work=fast_order(f,v)
        F,V,s,H=bridge_search(f,v)
        _,ww,wwork=fast_order(F,V)
        result=None
        if ww<=24:
            result,_,_=exact_from_residues(F,V,scale=-s,max_width=24,bit_bound=v.bit_count())
            assert result==ring_oracle(k)
        print('scrambled dense',v.bit_count(),'->',V.bit_count(),'width',w,'->',ww,
              'terms',len(f),'->',len(F),'bridges',[a[3] for a in H],
              'verified',result is not None,'sec',round(perf_counter()-t,3),flush=True)
    for seed in (912,913,914,2027,1111,1112):
        n=16
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(12)]+random_circuit(n,230,Random(seed))+[('CCX',3,n-2,n)]
        f,v,h=decision_polynomial(g,n);truth=reference(g,n)[0]
        _,_,_,H,_=transform(f,v,'axis')
        base=min([(f,v,0)]+[a for i,a in enumerate(H) if i%10==9 or i==len(H)-1],
                 key=lambda a:fast_order(*a[:2])[1:])
        A,B,S=base;_,w,work=fast_order(A,B);t=perf_counter()
        F,V,s,H=selective_expansions(A,B)
        _,ww,wwork=fast_order(F,V)
        p=exact(F,V,S+s,h)
        if p is not None:assert p==truth
        print('selective circuit',seed,'bits',B.bit_count(),'->',V.bit_count(),
              'width',w,'->',ww,'work',work,'->',wwork,'moves',[a[3] for a in H],
              'sec incl solve',round(perf_counter()-t,3),'verified',p is not None,flush=True)

if __name__=='__main__':
    import sys
    if '--bench' in sys.argv:benchmark()
    elif '--additional' in sys.argv:additional()
    else:test();structured()
