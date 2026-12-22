"""R10: collective cancellation in a virtual quadratic-feature space.
All arithmetic GF(2); exact gap preservation. No general BQP claim.
"""
from collections import defaultdict
from itertools import combinations
from random import Random
from fractions import Fraction
from time import perf_counter
from bqp_experiment_v5 import bitlist, binary_kernel, substitute, decision_polynomial, random_circuit, reference
from cancellation_geometry_v9 import gap, value, occs, transform, rank, planted, planted_oracle, balanced_directions, lift_high_degree, mul
from cancellation_geometry_v6 import factor_width, exact_from_residues
from cancellation_geometry_v7 import packed_frontier, cross_rank, profile
from cancellation_geometry_v8 import stress

def split(f,X):
    """f=h(Y)+sum_{x in X} x*g_x(Y), for an independent set X."""
    rows={x:set() for x in bitlist(X)};h=set()
    for m in f:
        x=m&X
        assert x.bit_count()<=1
        if x:rows[x].add(m^x)
        else:h.add(m)
    return frozenset(h),rows

def independent(f,v,mode=0):
    """Greedy maximal independent set in the phase's primal graph."""
    graph={x:0 for x in bitlist(v)}
    for m in f:
        for x in bitlist(m):graph[x]|=m^x
    order=sorted(graph,key=lambda x:(graph[x].bit_count(),x)) if mode==0 else (
          sorted(graph,key=lambda x:(-graph[x].bit_count(),x)) if mode==1 else list(graph))
    if mode==3:
        occ=occs(f)
        order=sorted(graph,key=lambda x:(-bool(balanced_directions({m^x for m in occ[x]})),
                                         graph[x].bit_count(),x))
    X=blocked=0
    for x in order:
        if not x&blocked:X|=x;blocked|=x|graph[x]
    return X

def row_reduce(rows):
    """Sparse echelon form on virtual quadratic, then linear, then constant slots.
    Row additions are invertible changes in multiplier coordinates.
    Return rank of quadratic feature block and affine rows, including zero rows.
    """
    pivots={};out={};qrank=0
    for x,g in rows.items():
        g=set(g)
        while g:
            p=max(g,key=lambda m:(m.bit_count(),m))
            if p not in pivots:
                pivots[p]=g
                if p.bit_count()==2:qrank+=1
                break
            g^=pivots[p]
        out[x]=frozenset(g)
    return out,qrank

def collective_rows(f,v,X):
    """G(f)=2^s G(F); row combinations can expose affine constraints.
    All affine rows are solved together; free multipliers are summed.
    """
    h,rows=split(f,X);reduced,qrank=row_reduce(rows)
    ys=v^X
    affine={x:g for x,g in reduced.items() if all(m.bit_count()<=1 for m in g)}
    if any(g=={0} for g in affine.values()):
        return frozenset({1}),1,0,{'zero':True,'qrank':qrank,'X':X.bit_count()}
    if not affine:return f,v,0,{'X':X.bit_count(),'qrank':qrank,'affine':0}
    # Echelon pivots are unique; solve in descending pivot order so subsequent
    # substitutions also rewrite the already-substituted expressions.
    rest=h^frozenset(x|m for x,g in reduced.items() if x not in affine for m in g)
    V=v^sum(affine)
    equations=sorted(((max(g),g) for g in affine.values() if g),reverse=True)
    for y,g in equations:
        assert y&ys and y.bit_count()==1
        rest=substitute(rest,y,g-{y});V^=y
    s=len(affine)
    return rest,V,s,{'X':X.bit_count(),'qrank':qrank,'affine':len(affine),'linear':len(equations),
                    'free':len(affine)-len(equations),'pairs':len({m for g in rows.values() for m in g if m.bit_count()==2})}

def common_radical(rows,Y):
    """Stack bilinear forms of all constraints. Kernel W gives simultaneous
    g(y+w)=g(y)+L(w) for all y,w; return independent directions by image rank.
    """
    eq=[]
    for g in rows.values():
        a=defaultdict(int)
        for m in g:
            if m.bit_count()==2:
                i,j=bitlist(m);a[i]^=j;a[j]^=i
        eq.extend(a.values())
    W=list(binary_kernel(eq,Y));images={};chosen=[]
    for w in W:
        L=sum(x for x,g in rows.items() if value(g,w)^value(g,0))
        r=L
        while r:
            p=r&-r
            if p in images:r^=images[p]
            else:
                images[p]=r;chosen.append(w);break
    return chosen,len(W)

def systematic(W):
    """Row-reduce direction vectors; pivot coordinates identify parameters."""
    rows={}
    for w in W:
        for p,r in rows.items():
            if w&p:w^=r
        if not w:continue
        p=w&-w
        for q,r in list(rows.items()):
            if r&p:rows[q]=r^w
        rows[p]=w
    return rows

def collective_columns(f,v,X):
    """Rotate a subspace jointly, then solve constraints in that basis."""
    h,rows=split(f,X)
    W,dim=common_radical(rows,v^X)
    if not W:return f,v,0,{'radical':dim,'rank':0}
    basis=systematic(W);P=sum(basis)
    # Invertible change: pivot coordinates parameterize entire direction basis.
    # Substitute nonpivot coordinates only; their replacements reference pivots.
    F=f
    for a in bitlist((v^X)&~P):
        shift={p for p,w in basis.items() if w&a}
        if shift:F=substitute(F,a,shift|{a})
    # Every pivot coordinate now appears only linearly within each g; use
    # row elimination to isolate constraints in these selected columns,
    # regardless of other quadratic monomials present.
    h,rows=split(F,X);pivots={};dependent={}
    for x,g in rows.items():
        g=set(g)
        while True:
            bits=[m for m in g if m&P]
            assert all(m in basis for m in bits)
            if not bits:dependent[x]=frozenset(g);break
            p=max(bits)
            if p in pivots:g^=pivots[p][1]
            else:pivots[p]=(x,g);break
    assert len(pivots)==len(W)
    # Back-substitute from largest pivot to smallest, including h and all
    # previously substituted constraints. Degrees can exceed 3 temporarily.
    R=h^frozenset(x|m for x,g in dependent.items() for m in g)
    for p,(x,g) in sorted(pivots.items(),reverse=True):
        R=substitute(R,p,g-{p})
    V=v^P^sum(x for x,g in pivots.values())
    return R,V,len(W),{'radical':dim,'rank':len(W),'X':X.bit_count()}

def universal_feature_lift(f,v,X):
    """Explicitly create one z,t pair per occupied quadratic feature slot.
    This makes all selected multiplier constraints affine at O(m^2) cost,
    but transfers nonlinear work into the product constraints.
    """
    h,rows=split(f,X)
    pairs=sorted({m for g in rows.values() for m in g if m.bit_count()==2})
    zmap={};extra=set();V=v
    for pair in pairs:
        z=1<<V.bit_length();t=z<<1;V|=z|t
        zmap[pair]=z;extra|={t|z,t|pair}
    F=h^extra^frozenset(x|zmap.get(m,m) for x,g in rows.items() for m in g)
    return frozenset(F),V,len(pairs)

def trim(f,v):
    used=0
    for m in f:used|=m
    return f,used,(v^used).bit_count()

def potential(f,v):
    return len(f)+v.bit_count()

def greedy_order(f,v):
    remaining=set(bitlist(v));cut=0;order=[]
    while remaining:
        a=min(remaining,key=lambda b:(cross_rank(f,cut|b),b))
        order.append(a);cut|=a;remaining.remove(a)
    return order

def pipeline(f,v,steps=100,mode='both'):
    """Bounded polynomial heuristic. No exponential search for directions.
    Only accept collective moves that lower potential, preserve cubic degree
    (or use bounded product lifts), and keep ordinary axis fallback.
    """
    f,v,s=trim(f,v);history=[];counts=defaultdict(int)
    for _ in range(steps):
        candidates=[]
        sets={independent(f,v,m) for m in (0,1,2,3)}
        for X in sorted(sets):
            if not X:continue
            methods=[('rows',collective_rows)]
            if mode=='both':methods.append(('columns',collective_columns))
            for label,fn in methods:
                F,V,k,meta=fn(f,v,X)
                if meta.get('zero'):return F,V,0,history,dict(counts)|{'zero':1}
                if not k:continue
                if max(map(int.bit_count,F),default=0)>3:
                    # Degree growth is real; do not hide it in an unbounded lift.
                    if len(F)>2*len(f)+16:continue
                    F,V,lifts=lift_high_degree(F,V);k-=lifts
                    label+='+lift'
                F,V,free=trim(F,V);k+=free
                if potential(F,V)<potential(f,v):
                    candidates.append((potential(F,V),-k,len(F),label,F,V,k,meta))
        if not candidates:break
        _,_,_,label,F,V,k,meta=min(candidates,key=lambda c:c[:4])
        f,v,s=F,V,s+k;counts[label]+=1
        history.append((f,v,s,meta))
    return f,v,s,history,dict(counts)

def test():
    rng=Random(1010);checks=defaultdict(int)
    for n in range(2,10):
        v=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for i in range(40):
            f=frozenset(m for m in terms if rng.random()<.15)
            X=independent(f,v,i%4);truth=gap(f,v)
            for name,fn in [('row',collective_rows),('column',collective_columns)]:
                F,V,s,_=fn(f,v,X)
                assert Fraction(gap(F,V))*Fraction(2)**s==truth,(name,n,f,X)
                checks[name]+=1
            F,V,s,_,_=pipeline(f,v)
            assert Fraction(gap(F,V))*Fraction(2)**s==truth
            checks['pipeline']+=1
            if n<=5:
                F,V,k=universal_feature_lift(f,v,X)
                assert gap(F,V)==truth<<k
                FF,VV,s,_=collective_rows(F,V,X)
                assert Fraction(gap(FF,VV))*Fraction(2)**(s-k)==truth
                checks['explicit lift']+=1
    print('PASS exact checks',dict(checks),flush=True)

def shared_quadratic(m):
    """No individual axis pivot or balanced direction. All m constraints
    share a full-rank quadratic on m bits; their differences are affine.
    m divisible by four => only y=0 satisfies all, so G=2^m.
    """
    assert m%4==0
    X=[1<<i for i in range(m)];Y=[1<<(m+i) for i in range(m)]
    Q={Y[i]|Y[i+1] for i in range(0,m,2)}
    f=frozenset(x|q for x in X for q in Q)^frozenset(x|y for x,y in zip(X,Y))
    # Nontrivial local phase on y, vanishes on unique satisfying assignment.
    f^=frozenset(Y[i]|Y[(i+1)%m]|Y[(i+2)%m] for i in range(m))
    return f,(1<<(2*m))-1,sum(X)

def scramble(f,v,seed):
    bits=list(bitlist(v));p=bits[:];Random(seed).shuffle(p);M=dict(zip(bits,p))
    return frozenset(sum(M[x] for x in bitlist(m)) for m in f),M

def demo():
    for m in (4,8,16,32,64,128):
        f,v,X=shared_quadratic(m);f,M=scramble(f,v,1000+m);X=sum(M[b] for b in bitlist(X))
        if m<=8:assert gap(f,v)==1<<m
        t=perf_counter();F,V,s,meta=collective_rows(f,v,X)
        F,V,free=trim(F,V);s+=free
        result,sizes=packed_frontier(F,V)
        assert Fraction(result)*Fraction(2)**s==1<<m
        # Automatic selection, not given true X.
        A,B,k,H,C=pipeline(f,v)
        r,ss=packed_frontier(A,B,max_states=30000)
        assert r is not None and Fraction(r)*Fraction(2)**k==1<<m
        print('shared quadratic','bits',2*m,'terms',len(f),'->',len(A),'remaining',B.bit_count(),
              'rank',rank(f,v),'->',rank(A,B),'virtual pairs',m*(m-1)//2,'occupied',meta['pairs'],
              'quadratic rank',meta['qrank'],'affine rows',meta['affine'],
              'automatic batches',C,'frontier peak',max(ss),'sec',round(perf_counter()-t,3),flush=True)
        if m<=16:
            t=perf_counter();G,W,l,_,C=transform(f,v,'rotate')
            print('  R9 remaining',W.bit_count(),'terms',len(G),'moves',C,'sec',round(perf_counter()-t,3),flush=True)
    for k in (8,24,64):
        f,v=planted(k);f,_=scramble(f,v,1024+k);t=perf_counter()
        F,V,s,H,C=pipeline(f,v)
        order=greedy_order(F,V);r,ss=packed_frontier(F,V,order,max_states=30000)
        assert r is not None and Fraction(r)*Fraction(2)**s==planted_oracle(k)
        print('triangle family',4*k,'->',V.bit_count(),'rank',max(profile(F,order)),'peak',max(ss),
              'batches',C,'sec',round(perf_counter()-t,3),flush=True)

def lift_demo():
    """Compare no lift, occupied slots only, and full slot budget."""
    for m in (4,8,16,32):
        f,v,X=shared_quadratic(m)
        F,V,k=universal_feature_lift(f,v,X)
        A,B,s,meta=collective_rows(F,V,X)
        A,B,free=trim(A,B);s+=free
        r,ss=packed_frontier(A,B,greedy_order(A,B),max_states=30000)
        assert r is not None and Fraction(r)*Fraction(2)**(s-k)==1<<m
        print('explicit lift',v.bit_count(),'->',V.bit_count(),'->',B.bit_count(),
              'product pairs',k,'full pair slots',m*(m-1)//2,'terms',len(f),'->',len(A),
              'rank',rank(A,B),'peak',max(ss),flush=True)

def controls():
    """Unplanted phases, independent seeds; distinguish compression from
    exact solution. A capped solve is not treated as a negative result."""
    for n in (12,24,48,96):
        for seed in (44,45,46):
            rng=Random(seed+n);v=(1<<n)-1
            f=set()
            while len(f)<3*n:
                f.add(sum(1<<j for j in rng.sample(range(n),3)))
            f=frozenset(f)
            X=independent(f,v);_,rows=split(f,X);rr,q=row_reduce(rows)
            t=perf_counter();F,V,s,H,C=pipeline(f,v)
            r0=rank(f,v);r1=rank(F,V)
            if n==12:
                assert Fraction(gap(F,V))*Fraction(2)**s==gap(f,v)
                status='brute verified'
            else:
                # Only contract below a conservative hard cap on width.
                w=factor_width(F,V)
                if w<=16:
                    a,_,_=exact_from_residues(F,V)
                    if factor_width(f,v)<=16:
                        b,_,_=exact_from_residues(f,v)
                        assert Fraction(a)*Fraction(2)**s==b
                        status='CRT cross-check'
                    else:status='reduced CRT only'
                else:status='width cap'
            print('unplanted sparse',n,seed,'X',X.bit_count(),'quadratic rank',q,
                  'bits',V.bit_count(),'rank',r0,'->',r1,'batches',C,
                  'sec',round(perf_counter()-t,3),status,flush=True)

def lift_controls():
    """Test actual expansion on unplanted phases where virtual rotation fails."""
    for n in (12,24,48,96):
        rng=Random(44+n);v=(1<<n)-1;f=set()
        while len(f)<3*n:
            f.add(sum(1<<j for j in rng.sample(range(n),3)))
        f=frozenset(f);X=independent(f,v)
        t=perf_counter();F,V,k=universal_feature_lift(f,v,X)
        A,B,s,meta=collective_rows(F,V,X)
        A,B,free=trim(A,B);s+=free
        r0=rank(f,v);r1=rank(A,B);w0=factor_width(f,v);w1=factor_width(A,B)
        status='not solved (width cap)'
        if w1<=16 and w0<=16:
            a,_,_=exact_from_residues(A,B);b,_,_=exact_from_residues(f,v)
            assert Fraction(a)*Fraction(2)**(s-k)==b
            status='CRT verified'
        print('unplanted explicit lift','bits',n,'->',V.bit_count(),'->',B.bit_count(),
              'occupied slots',k,'terms',len(f),'->',len(A),'rank',r0,'->',r1,
              'width',w0,'->',w1,'sec',round(perf_counter()-t,3),status,flush=True)

def benchmark():
    for n,d,seed in [(n,d,s) for n,d in ((8,75),(12,140),(16,230)) for s in (912,913,914)]+[(16,270,2027)]:
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        f,v,h=decision_polynomial(g,n);truth=reference(g,n)[0]
        print('circuit',n+1,seed,'initial',v.bit_count(),len(f),'width',factor_width(f,v),'rank',rank(f,v),flush=True)
        for mode in ('axis','collective+axis'):
            t=perf_counter();stages=[(f,v,0)];C={}
            if mode=='axis':F,V,s=f,v,0
            else:
                F,V,s,H,C=pipeline(f,v)
                stages.extend((a,b,c) for a,b,c,_ in H)
            F,V,k,H,counts=transform(F,V,'axis')
            stages.extend((a,b,c+s) for i,(a,b,c) in enumerate(H) if i%10==9 or i==len(H)-1)
            # Width-aware selection, unlike R9's rank-only choice.
            metrics=[(factor_width(a,b),rank(a,b),i) for i,(a,b,c) in enumerate(stages)]
            w,r,i=min(metrics);A,B,S=stages[i]
            prep=perf_counter()-t;t=perf_counter()
            if w<=23:
                g0,_,_=exact_from_residues(A,B,bit_bound=max(0,h//2-S))
                p=Fraction(1,2)-Fraction(g0)*Fraction(2)**(S-h//2-1)
                assert p==truth;status='verified'
            else:status='width cap'
            print(' ',mode,'selected',B.bit_count(),len(A),'width',w,'rank',r,'batches',C,
                  'prep',round(prep,3),'solve',round(perf_counter()-t,3),status,flush=True)
if __name__=='__main__':
    import sys
    if '--bench' in sys.argv:benchmark()
    elif '--controls' in sys.argv:controls();lift_controls()
    else:test();demo();lift_demo()
