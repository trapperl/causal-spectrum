"""Round 9: rotated constraint contraction and nonlinear coordinate shears.
Exact identities, bounded heuristic search; no general polynomial-time claim.
"""
from collections import defaultdict
from itertools import combinations
from random import Random
from time import perf_counter
from fractions import Fraction
from bqp_experiment_v5 import bitlist, binary_kernel, substitute, decision_polynomial, random_circuit, reference
from cancellation_geometry_v6 import factor_width, exact_from_residues
from cancellation_geometry_v7 import profile, packed_frontier, cross_rank
from cancellation_geometry_v8 import stress, subassignments

def gap(f,v):
    return sum(1-2*(sum(m&a==m for m in f)&1) for a in subassignments(v))

def mul(f,g):
    out=set()
    for a in f:
        for b in g:
            c=a|b
            if c in out:out.remove(c)
            else:out.add(c)
    return frozenset(out)

def value(f,a):
    return sum(m&a==m for m in f)&1

def occs(f):
    occ=defaultdict(set)
    for m in f:
        for x in bitlist(m):occ[x].add(m)
    return occ

def balanced_directions(g):
    """D_w g = 1 iff w in radical of quadratic bilinear form
    and g(w)+g(0)=1. Find a basis and bounded pair combinations.
    """
    rows=defaultdict(int);v=0
    for m in g:
        v|=m
        if m.bit_count()==2:
            a,b=bitlist(m);rows[a]^=b;rows[b]^=a
    basis=list(binary_kernel(rows.values(),v))
    good=[w for w in basis if value(g,w)^value(g,0)]
    bad=[w for w in basis if not (value(g,w)^value(g,0))]
    return sorted(set(good+[a^b for a in good[:4] for b in bad[:8]]),
                  key=lambda a:(a.bit_count(),a))

def rotate(f,w,y):
    """Coordinate y parameterizes direction w, other coordinates fixed."""
    for a in bitlist(w^y):
        f=substitute(f,a,{a,y})
    return f

def rotated_pivot(f,x,w,y):
    """G(f)=2 G(F). Rotate neighbors of x so g=D_x f=y+g0.
    Then sum x, set y=g0. Input f of degree <=3."""
    assert x&w==0 and y&w==y and y.bit_count()==1
    f=rotate(f,w,y)
    g={m^x for m in f if m&x}
    assert y in g and all(not m&y for m in g-{y})
    return substitute(frozenset(m for m in f if not m&x),y,g-{y})

def lift_high_degree(f,v):
    """Exact degree reduction by auxiliary product constraints.
    G(lifted)=2^lifts G(f). Greedily share frequently used products."""
    lifts=0
    while any(m.bit_count()>3 for m in f):
        counts=defaultdict(int)
        for m in f:
            if m.bit_count()>3:
                for a,b in combinations(bitlist(m),2):counts[a|b]+=1
        p=max(counts,key=lambda a:(counts[a],-a))
        z=1<<v.bit_length();t=z<<1;v|=z|t
        changed={(m^p)|z for m in f if m&p==p and m.bit_count()>3}
        f=frozenset(m for m in f if not (m&p==p and m.bit_count()>3))^changed^{t|z,t|p}
        lifts+=1
    return f,v,lifts

def shear(f,x,g):
    """Invertible nonlinear coordinate transform x <- x XOR g."""
    assert all(not m&x for m in g)
    d={m^x for m in f if m&x}
    return f^mul(d,g)

def best_shear(f,v):
    """Search local linear/product shifts; update only affected terms.
    Do not allow degree increase; require strict term decrease."""
    best=None
    for x,ts in occs(f).items():
        d={m^x for m in ts};near=0
        for m in d:near|=m
        bs=list(bitlist(near))
        # Include nearby pairs, not all O(n^2) global pairs.
        for a in bs+[a|b for a,b in combinations(bs,2)]:
            change=mul(d,{a})
            if any(m.bit_count()>3 for m in change):continue
            delta=len(change)-2*len(change&f)
            if delta<0:
                score=(delta,-a.bit_count(),x,a)
                if best is None or score<best[0]:best=score,f^change
    return None if best is None else best[1]

def axis_options(f,v,occ):
    """Local exact delta without constructing the full phase per candidate."""
    for x,ts in occ.items():
        g={m^x for m in ts};nonlinear=0
        for m in g:
            if m.bit_count()>1:nonlinear|=m
        for y in sorted(g):
            if y.bit_count()!=1 or y&nonlinear:continue
            yt=occ[y]-ts
            add=mul({m^y for m in yt},g-{y})
            if any(m.bit_count()>3 for m in add):continue
            # add cannot contain x or y: removed terms disjoint from add.
            delta=len(add)-2*len(add&f)-len(ts)-len(yt)
            yield (delta,x,y),ts|yt,add

def local_rotation_options(f,v,occ,allow_lift=False,cap=32):
    candidates=[]
    for x,ts in occ.items():
        g={m^x for m in ts}
        for w in balanced_directions(g):
            if w.bit_count()<2:continue
            # Favor small rotations and small supports.
            for y in bitlist(w):
                cost=sum(len(occ[a]) for a in bitlist(w))
                candidates.append((cost,w.bit_count(),x,w,y))
    for _,_,x,w,y in sorted(candidates)[:cap]:
        new=rotated_pivot(f,x,w,y);vv=v^x^y;s=1
        if any(m.bit_count()>3 for m in new):
            if not allow_lift:continue
            new,vv,k=lift_high_degree(new,vv);s-=k
        # Penalize both new variables and new terms; reject nonprogress.
        if vv.bit_count()>=v.bit_count() and len(new)>=len(f):continue
        yield new,vv,s

def transform(f,v,mode='rotate',steps=500):
    """Axis baseline or rotate/shear/lift variant. Maintain G(original)=2^s G(f).
    Stop on lack of progress or budget. A zero gap is canonicalized."""
    s=0;history=[];counts=defaultdict(int)
    for _ in range(steps):
        occ=occs(f);used=sum(occ);free=v&~used
        if free:s+=free.bit_count();v^=free
        if any(ts=={x} for x,ts in occ.items()):
            return frozenset({1}),1,s,history,dict(counts)
        opts=list(axis_options(f,v,occ))
        base=None
        if opts:
            score,removed,add=min(opts,key=lambda a:a[0])
            _,x,y=score
            base=(f-removed)^add,v^x^y,1,'axis'
        # Most circuit pivots are ordinary; search expensive alternatives only
        # when the axis move fails to reduce term count substantially.
        options=[base] if base else []
        if mode!='axis' and (base is None or len(base[0])>=len(f)-2):
            options += [(a,b,c,'rotate/lift' if c<1 else 'rotate')
                        for a,b,c in local_rotation_options(f,v,occ,mode=='lift')]
            if mode in ('shear','lift'):
                sh=best_shear(f,v)
                if sh is not None:options.append((sh,v,0,'shear'))
        if not options:break
        F,V,k,kind=min(options,key=lambda a:(len(a[0])+a[1].bit_count(),len(a[0]),a[1].bit_count()))
        # Axis contractions may increase terms; allow them like R8.
        # Other moves have strict improvement in potential to avoid cycles.
        if kind!='axis' and len(F)+V.bit_count()>=len(f)+v.bit_count():break
        f,v,s=F,V,s+k;counts[kind]+=1
        history.append((f,v,s))
    return f,v,s,history,dict(counts)

def test():
    rng=Random(910)
    checks=defaultdict(int)
    for n in range(3,10):
        v=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(30):
            f=frozenset(m for m in terms if rng.random()<.2)
            truth=gap(f,v)
            x=rng.choice(list(bitlist(v)));a,b=rng.sample(list(bitlist(v^x)),2)
            assert gap(shear(f,x,{a|b}),v)==truth;checks['shear identity']+=1
            for y,ts in occs(f).items():
                g={m^y for m in ts}
                for w in balanced_directions(g):
                    assert all(value(g,z)^value(g,z^w)==1 for z in subassignments(v^y))
                    p=w&-w;F=rotated_pivot(f,y,w,p)
                    assert 2*gap(F,v^y^p)==truth;checks['rotated']+=1
                    if max(map(int.bit_count,F),default=0)>3 and n<=7:
                        FF,V,k=lift_high_degree(F,v^y^p)
                        assert gap(FF,V)==gap(F,v^y^p)<<k;checks['lift identity']+=1
            for mode in ('axis','rotate','shear','lift'):
                F,V,s,_,_=transform(f,v,mode)
                assert Fraction(gap(F,V))*Fraction(2)**s==truth
                checks['pipeline '+mode]+=1
    print('PASS',dict(checks),flush=True)

def planted(k):
    """A chain of triangle constraints (no isolated coordinate pivot).
    Each triangle derivative ab+ac+bc toggles along 111.
    Neighbor interactions use a+b, so are invariant under that rotation."""
    f=frozenset();v=(1<<(4*k))-1
    for i in range(k):
        x,a,b,c=(1<<(4*i+j) for j in range(4))
        f^={x|a|b,x|a|c,x|b|c}
        if i>=2:
            parities=[{1<<(4*j+1),1<<(4*j+2)} for j in (i-2,i-1,i)]
            f^=mul(mul(parities[0],parities[1]),parities[2])
    # Sum x imposes majority(a,b,c)=0. For each a+b and each other
    # independent complement exactly one solution per orbit; each group
    # contributes a factor 4 per fixed parity, including x's factor 2.
    return f,v

def planted_oracle(k):
    w={(a,b):16 for a in (0,1) for b in (0,1)}
    for _ in range(2,k):
        z=defaultdict(int)
        for (a,b),weight in w.items():
            for c in (0,1):z[b,c]+=4*weight*(-1)**(a*b*c)
        w=z
    return sum(w.values())

def rank(f,v):
    return max(profile(f,list(bitlist(v))))

def planted_demo():
    for k in (2,8,24,64):
        f,v=planted(k)
        if k==2:assert gap(f,v)==planted_oracle(k)
        print('planted groups',k,'bits',v.bit_count(),'axis moves',len(list(axis_options(f,v,occs(f)))),flush=True)
        for mode in ('axis','rotate','shear'):
            t=perf_counter();F,V,s,H,C=transform(f,v,mode)
            result,sizes=packed_frontier(F,V)
            assert result is not None
            assert Fraction(result)*Fraction(2)**s==planted_oracle(k)
            print(' ',mode,'bits',V.bit_count(),'terms',len(F),'rank',rank(F,V),'peak',max(sizes),
                  'moves',C,'time',round(perf_counter()-t,4),flush=True)

def scrambled_demo():
    """Hide the useful coordinate geometry by a fixed random permutation."""
    for k in (8,16,24,40):
        f,v=planted(k);bits=list(bitlist(v));perm=bits[:]
        Random(1009+k).shuffle(perm);mapping=dict(zip(bits,perm))
        f=frozenset(sum(mapping[b] for b in bitlist(m)) for m in f)
        r=rank(f,v)
        t=perf_counter();F,V,s,H,C=transform(f,v,'rotate')
        rr=rank(F,V);result,sizes=packed_frontier(F,V,max_states=30000)
        print('scrambled groups',k,'bits',v.bit_count(),'->',V.bit_count(),
              'rank',r,'->',rr,'frontier peak',max(sizes),
              'moves',C,'time',round(perf_counter()-t,3),
              'completed' if result is not None else 'natural order cap',flush=True)
        if result is None:
            cut=0;remaining=set(bitlist(V));order=[]
            while remaining:
                a=min(remaining,key=lambda b:(cross_rank(F,cut|b),b))
                cut|=a;order.append(a);remaining.remove(a)
            result,sizes=packed_frontier(F,V,order,max_states=30000)
            print('  greedy reorder rank',max(profile(F,order)),
                  'peak',max(sizes),'completed',result is not None,flush=True)
        assert result is not None
        assert Fraction(result)*Fraction(2)**s==planted_oracle(k)

def expand_rotate_demo():
    """A genuine expansion enabled by a degree-four collapse.
    Start with a triangle constraint and three cubic interactions.
    Rotating a into direction abc gives a=bc; replacing a by bc
    makes three quartics. Lift their common product bc into one bit.
    The same representation can be obtained by expanding BEFORE rotating.
    """
    x,a,b,c,d,e,j,k,l,m=(1<<i for i in range(10))
    v=(1<<10)-1
    f=frozenset({x|a|b,x|a|c,x|b|c,a|d|e,a|j|k,a|l|m})
    F=rotated_pivot(f,x,a|b|c,a)
    V=v^x^a
    assert max(map(int.bit_count,F))==4
    A,B,s=lift_high_degree(F,V)
    assert s==1 and gap(f,v)==gap(A,B)
    # An independent check of the auxiliary-product lift:
    # replace bc in the triangle, then rotate along abc while
    # preserving the lifted bc interaction by rotating its constraint.
    z=1<<10;t=z<<1
    expanded=f^{x|b|c,x|z,t|z,t|b|c}
    assert gap(expanded,v|z|t)==2*gap(f,v)
    # Equivalent operation: lift the quartic product
    # in the new coordinates, rather than shortcutting the constraint.
    # Rotate the original phase, insert t(z+bc), then shear x by t.
    rotated=rotate(f,a|b|c,a)
    expanded_rot=rotated^{t|z,t|b|c}
    sheared=shear(expanded_rot,t,{x}) # x term transfers bc into z
    assert gap(sheared,v|z|t)==2*gap(f,v)
    collapsed=substitute(frozenset(q for q in sheared if not q&x),a,{z})
    assert gap(collapsed,(v|z|t)^x^a)==gap(f,v)
    assert collapsed==A
    print('expand-rotate-collapse gadget: bits',v.bit_count(),'->', (v|z|t).bit_count(),
          '->',B.bit_count(),'terms',len(f),'->',len(A),'rank',rank(f,v),'->',rank(A,B),
          'width',factor_width(f,v),'->',factor_width(A,B),'gap',gap(f,v),flush=True)

def benchmark():
    cases=[(n,d,seed) for n,d in ((8,75),(12,140),(16,230)) for seed in (912,913,914)]
    for n,d,seed in cases+[(16,270,2027)]:
        if seed==2027:g,n=stress()
        else:
            g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        f,v,h=decision_polynomial(g,n);truth=reference(g,n)[0]
        t=perf_counter();w= factor_width(f,v);r=rank(f,v)
        print('circuit',n+1,d,seed,'initial',v.bit_count(),len(f),'width/rank',w,r,flush=True)
        for mode in ('axis','rotate','shear','lift'):
            t=perf_counter();F,V,s,H,C=transform(f,v,mode)
            candidates=[(f,v,0)]+[z for i,z in enumerate(H) if i%10==9 or i==len(H)-1]
            # Select representation by cheap rank profile, not knowledge of answer.
            rr,i=min((rank(a,b),i) for i,(a,b,c) in enumerate(candidates))
            A,B,S=candidates[i]
            ww=factor_width(A,B)
            prep=perf_counter()-t;t=perf_counter()
            if ww<=23:
                result,_,_=exact_from_residues(A,B,bit_bound=max(0,h//2-S))
                p=Fraction(1,2)-Fraction(result)*Fraction(2)**(S-h//2-1)
                assert p==truth
                status='verified'
            else:status='width cap'
            print(' ',mode,'selected',B.bit_count(),len(A),'width/rank',ww,rr,'moves',C,
                  'prep',round(prep,3),'solve',round(perf_counter()-t,3),status,flush=True)

if __name__=='__main__':
    import sys
    if '--bench' in sys.argv:benchmark()
    else:test();planted_demo();scrambled_demo();expand_rotate_demo()
