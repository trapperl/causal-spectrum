"""R16: certified approximation after exact cancellation.
Integer arithmetic throughout. No claim of general polynomial time.
Two methods: capped signed interfaces, directional autocorrelation bounds.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction
from heapq import heappush, heappop
from math import isqrt
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist, substitute, decision_polynomial, reference, random_circuit
from cancellation_geometry_v9 import gap, transform
from cancellation_geometry_v11 import fast_order
from cancellation_geometry_v12 import merge, Stats, evaluate
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v8 import stress
from cancellation_geometry_v15 import search

@dataclass
class Approx:
    table: dict
    error: int
    norm: int

def capped(f,root,k):
    """Keep k largest signed weights after each exact merge.
    Bilinearity and triangle inequality give a rigorous propagated L1 error.
    A merge has at most k^2 pairs and k^2 temporary keys, not just k.
    """
    stats=Stats();drops=Counter()
    def rec(t):
        if t.left is None:
            out={}
            for x in (0,t.S) if t.S else (0,):
                key=sum(1<<i for i,c in enumerate(t.cols) if x and x|c in f)
                w=-1 if x and x in f else 1
                old,rep=out.get(key,(0,x));out[key]=old+w,rep
            out={a:z for a,z in out.items() if z[0]}
            error=0
        else:
            a,b=rec(t.left),rec(t.right)
            # Upper bound either exact child norm by its unsigned path count.
            na=min(1<<t.left.S.bit_count(),a.norm+a.error)
            nb=min(1<<t.right.S.bit_count(),b.norm+b.error)
            error=min(a.error*nb+a.norm*b.error,
                      b.error*na+b.norm*a.error)
            out=merge(f,t,a.table,b.table,stats,max(4,k*k),10**30)
        drops['temporary_peak']=max(drops['temporary_peak'],len(out))
        if len(out)>k:
            ranked=sorted(out.items(),key=lambda p:(-abs(p[1][0]),p[0]))
            d=sum(abs(w) for _,(w,_) in ranked[k:])
            drops['mass']+=d;drops['keys']+=len(out)-k
            error+=d;out=dict(ranked[:k])
        norm=sum(abs(w) for w,_ in out.values())
        error=min(error,(1<<t.S.bit_count())+norm)
        stats.peak=max(stats.peak,len(out))
        return Approx(out,error,norm)
    a=rec(root);g=a.table.get(0,(0,0))[0]
    if 0 in f:g=-g
    return g,a.error,stats,drops

def derivative(f,a):
    """ANF of f(x+a)+f(x), degree decreases at least one."""
    out=set()
    for m in f:
        s=m&a
        while s:
            out.symmetric_difference_update({m^s})
            s=(s-1)&m&a
    return frozenset(out)

def quadratic_gap(f,v):
    """Exact quadratic Gauss sum by eliminating a coupled pair.
    Sum over x: 2 * constrain y = derivative_without_y.
    Substituting an affine expression retains degree <=2.
    """
    scale=1
    while True:
        q=next((m for m in f if m.bit_count()==2),None)
        if q is None:
            if any(f-{0}):return 0
            return (-scale if 0 in f else scale)*(1<<v.bit_count())
        x=q&-q;y=q^x
        d=frozenset(m^x for m in f if m&x)
        f=substitute(frozenset(m for m in f if not m&x),y,d-{y})
        v^=q;scale*=2

def degree_bound(f,v):
    n=v.bit_count();d=max(map(int.bit_count,f),default=0)
    if not f-{0}:return 1<<n
    return (1<<n)-(1<<(n-d+1))

def correlation_bound(f,v,directions):
    """Projection on translations by subgroup H:
    |G|^2 <= (2^n/|H|) sum_{a in H} G(D_a f).
    All derivative gaps are quadratic, hence exact in poly time each.
    """
    span=[0];best=degree_bound(f,v);total=1<<v.bit_count()
    for a in directions:
        assert a and not a&~v and a not in span
        new=[x^a for x in span]
        total+=sum(quadratic_gap(derivative(f,x),v) for x in new)
        span+=new
        assert total>=0
        best=min(best,isqrt((total<<v.bit_count())//len(span)))
    return best

def chosen_directions(f,v,k):
    # Cheap heuristic: high cubic incidence first, fixed deterministic order.
    counts=Counter(x for m in f if m.bit_count()==3 for x in bitlist(m))
    return sorted(bitlist(v),key=lambda x:(-counts[x],x))[:k]

def outcome(g,e,den):
    lo=max(Fraction(0),(1-Fraction(g+e,den))/2)
    hi=min(Fraction(1),(1-Fraction(g-e,den))/2)
    assert lo<=hi
    return ('YES' if lo>Fraction(1,2) else 'NO' if hi<Fraction(1,2) else '?'),lo,hi

def branch_interval(f,v,den,budget=64,k=2,policy=None):
    """Best-first unresolved subproblems; exact cancellation before bounds.
    No reference oracle. The bound is deterministic, not a confidence score.
    """
    queue=[];counter=0;known=0;radius=0
    def push(f,v,scale):
        nonlocal counter,known,radius
        F,V,s,_,_=transform(f,v,'axis')
        scale*=1<<s
        if max(map(int.bit_count,F),default=0)<=2:
            known+=scale*quadratic_gap(F,V);return
        b=scale*correlation_bound(F,V,chosen_directions(F,V,k))
        if b:
            counter+=1;radius+=b
            heappush(queue,(-b,counter,F,V,scale))
    push(f,v,1);steps=0
    best_lo=known-radius;best_hi=known+radius
    while queue and steps<budget:
        if best_lo>0 or best_hi<0:break
        neg,_,F,V,scale=heappop(queue);radius+=neg
        x=policy(F,V) if policy else chosen_directions(F,V,1)[0]
        push(frozenset(m for m in F if not m&x),V^x,scale)
        push(substitute(F,x,{0}),V^x,scale)
        steps+=1
        best_lo=max(best_lo,known-radius);best_hi=min(best_hi,known+radius)
        assert best_lo<=best_hi
    return best_lo,best_hi,steps,len(queue)

def checkpoint(g,out):
    f,v,h=decision_polynomial(g,out);assert h%2==0
    F,V,s,H,_=transform(f,v,'axis')
    points=[(f,v,0),(F,V,s)]+[a for i,a in enumerate(H) if i%10==9]
    A,B,S=min(points,key=lambda a:fast_order(*a[:2])[1:])
    return A,B,Fraction(2)**(h//2-S)

def tests():
    rng=Random(1616);checks=Counter()
    for n in range(1,10):
        v=(1<<n)-1;terms=[m for m in range(1<<n) if m.bit_count()<=3]
        for i in range(30):
            f=frozenset(m for m in terms if rng.random()<.18)
            truth=gap(f,v)
            a=rng.randrange(1<<n);d=derivative(f,a)
            assert quadratic_gap(d,v)==gap(d,v)
            assert all((sum(m&x==m for m in d)&1)==
                       (sum(m&x==m for m in f)+sum(m&(x^a)==m for m in f))%2
                       for x in range(1<<n))
            checks['derivative and quadratic gap']+=1
            bound=correlation_bound(f,v,chosen_directions(f,v,min(3,n)))
            assert abs(truth)<=bound
            assert correlation_bound(f,v,list(bitlist(v)))==abs(truth)
            checks['correlation bound']+=1
            root,_=ordered_tree(f,list(bitlist(v)))
            for cap in (1,2,4,8):
                g,e,_,_=capped(f,root,cap)
                assert abs(g-truth)<=e
                checks['truncated table']+=1
            lo,hi,_,_=branch_interval(f,v,1,4)
            assert lo<=truth<=hi
            checks['branch interval']+=1
    print('PASS',dict(checks),flush=True)

def bench():
    cases=[]
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(16,270,2027),
                     (10,110,1402),(14,170,1404),(12,140,1502)):
        if seed==2027:g,n=stress()
        else:g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
        cases.append((str(seed),g,n))
    # Guaranteed promise controls: output 1 requires both independent
    # fair bits to be 1 and original output to be 1, so p<=1/4.
    for n,d,seed in ((8,75,1611),(10,110,1612),(12,140,1613)):
        g=[('H',q) for q in range(n)]+random_circuit(n,d,Random(seed))
        g += [('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
        cases.append((str(seed)+'-NO',g,n+3))
        cases.append((str(seed)+'-YES',g+[('X',n+3)],n+3))
    for label,gates,out in cases:
        p=reference(gates,out)[0]
        f,v,den=checkpoint(gates,out)
        root,_=ordered_tree(f,list(bitlist(v)))
        F,V,s,t,_,_,_=search(f,v,list(bitlist(v)),steps=2,initial=root)
        den/=Fraction(2)**s;truth=(1-2*p)*den
        print('CASE',label,'bits',V.bit_count(),'p',float(p),'den exponent',den.numerator.bit_length()-den.denominator.bit_length(),flush=True)
        for cap in (32,128,512):
            start=perf_counter();a,e,st,ds=capped(F,t,cap)
            assert abs(a-truth)<=e
            verdict,lo,hi=outcome(a,e,den)
            assert lo<=p<=hi
            print('table',cap,'pairs',st.pairs,'peak',st.peak,'drops',ds['keys'],
                  'error/den',float(Fraction(e,den)),'interval',float(lo),float(hi),
                  'decision',verdict,'sec',round(perf_counter()-start,3),flush=True)
        start=perf_counter();lo,hi,steps,queued=branch_interval(F,V,den,32,2)
        assert lo<=truth<=hi
        verdict,pl,ph=outcome(Fraction(lo+hi,2),Fraction(hi-lo,2),den)
        print('branch',steps,'queue',queued,'interval',float(pl),float(ph),
              'decision',verdict,'sec',round(perf_counter()-start,3),flush=True)

def features(f,v,x):
    """Local, polynomial-size phase geometry; no gap labels at inference."""
    D=[m^x for m in f if m&x]
    linear=sum(m.bit_count()==1 for m in D)
    quad=[m for m in D if m.bit_count()==2]
    neighbor=0
    for m in D:neighbor|=m
    nonlinear=0
    for m in quad:nonlinear|=m
    n=max(1,v.bit_count())
    # A linear pivot appears in the derivative but not its quadratic support.
    pivot=sum(m.bit_count()==1 and not m&nonlinear for m in D)
    close=sum(1 for m in f if not m&x and m&neighbor)
    return [1, len(D)/n, len(quad)/n, linear/n, neighbor.bit_count()/n,
            pivot/n, close/max(1,len(f)), len(f)/n**2]

def teacher(f,v,x,k=2):
    """Exact local lookahead: lower combined certified residual radius is better."""
    total=0
    for q in (frozenset(m for m in f if not m&x),substitute(f,x,{0})):
        F,V,s,_,_=transform(q,v^x,'axis')
        if max(map(int.bit_count,F),default=0)>2:
            total+=(1<<s)*correlation_bound(F,V,chosen_directions(F,V,k))
    return 1-total/(1<<v.bit_count())

def train_policy():
    """Tiny linear ridge regression. Train on synthetic cubic phases only.
    Solve the normal equations with pivoted Gaussian elimination.
    """
    rng=Random(16001);rows=[]
    for n in (7,9,11,13):
        v=(1<<n)-1
        terms=[m for m in range(1<<n) if 1<=m.bit_count()<=3]
        for _ in range(45):
            f=frozenset(m for m in terms if rng.random()<rng.choice((.08,.13,.2)))
            F,V,_,_,_=transform(f,v,'axis')
            if max(map(int.bit_count,F),default=0)<3:continue
            for x in bitlist(V):rows.append((features(F,V,x),teacher(F,V,x)))
    d=len(rows[0][0])
    M=[[sum(a[i]*a[j] for a,y in rows)+(.05 if i==j else 0)
        for j in range(d)]+[sum(a[i]*y for a,y in rows)] for i in range(d)]
    for i in range(d):
        p=max(range(i,d),key=lambda j:abs(M[j][i]))
        M[i],M[p]=M[p],M[i]
        z=M[i][i];M[i]=[x/z for x in M[i]]
        for j in range(d):
            if i!=j:
                z=M[j][i];M[j]=[a-z*b for a,b in zip(M[j],M[i])]
    w=[a[-1] for a in M]
    def policy(f,v):
        return max(bitlist(v),key=lambda x:(sum(a*b for a,b in zip(w,features(f,v,x))),-x))
    return policy,w,len(rows)

def learning_bench():
    policy,w,n=train_policy()
    print('TRAIN',n,'weights',[round(a,4) for a in w],flush=True)
    rng=Random(16002);counts=Counter()
    for n in (8,10,12,14):
        v=(1<<n)-1;terms=[m for m in range(1<<n) if 1<=m.bit_count()<=3]
        for _ in range(25):
            f=frozenset(m for m in terms if rng.random()<.13)
            F,V,_,_,_=transform(f,v,'axis')
            if max(map(int.bit_count,F),default=0)<3:continue
            a=teacher(F,V,chosen_directions(F,V,1)[0])
            b=teacher(F,V,policy(F,V))
            counts['better' if b>a else 'worse' if b<a else 'tie']+=1
    print('HELDOUT synthetic local teacher score',dict(counts),flush=True)
    for n,d,seed in ((8,75,912),(12,140,914),(16,230,1112),(10,110,1612),(12,140,1613)):
        if seed>=1612:
            g=[('H',q) for q in range(n)]+random_circuit(n,d,Random(seed))
            g += [('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
            out=n+3
        else:
            g=[('H',q) for q in range(min(n,12))]+random_circuit(n,d,Random(seed))+[('CCX',3,n-2,n)]
            out=n
        p=reference(g,out)[0]
        f,v,den=checkpoint(g,out);root,_=ordered_tree(f,list(bitlist(v)))
        F,V,s,t,_,_,_=search(f,v,list(bitlist(v)),steps=2,initial=root)
        den/=Fraction(2)**s;truth=(1-2*p)*den
        for label,pol,k in [('incidence-degree',None,0),('incidence-corr',None,2),('learned-corr',policy,2)]:
            start=perf_counter();lo,hi,steps,queued=branch_interval(F,V,den,64,k,pol)
            assert lo<=truth<=hi
            verdict,pl,ph=outcome(Fraction(lo+hi,2),Fraction(hi-lo,2),den)
            print('LEARN',seed,label,'steps',steps,'queue',queued,'interval',float(pl),float(ph),
                  'normalized width',float(Fraction(hi-lo,den)),'decision',verdict,'sec',round(perf_counter()-start,3),flush=True)

def unsigned_sample(gates,rng,initial=0):
    """Sample classical paths, ignoring signs (proposal only, never evidence)."""
    x=initial
    for name,*qs in gates:
        t=1<<qs[-1];c=sum(1<<q for q in qs[:-1])
        if name=='H':
            x=(x&~t)|(t if rng.getrandbits(1) else 0)
        elif x&c==c:x^=t
    return x

def adaptive_witness(gates,out,budget=24):
    """Extend R5 witness certificate: infer a commuting reverse suffix,
    then sample unsigned path proposals in each basis. Only exact squared
    amplitudes provide evidence. Never add masses across bases.
    """
    from bqp_experiment_v5 import gap_amplitude_sq, BudgetExceeded
    from bqp_experiment_v5 import cancel_involutions
    wires=sorted({out,*(q for g in gates for q in g[1:])})
    inverse=[]
    for g in reversed(gates):
        if g[-1]==out:break
        inverse.append(g)
    had=[('H',q) for q in wires if q!=out]
    frames=[[],had,inverse,inverse+had]
    rng=Random(1619);lo=Fraction(0);hi=Fraction(1);work=0
    seen=set()
    for frame in frames:
        circ=cancel_involutions(gates+frame)
        key=tuple(circ)
        if key in seen:continue
        seen.add(key)
        c=Counter(unsigned_sample(circ,rng) for _ in range(512))
        # Always try simple states too, as interference may concentrate mass.
        proposal=list(dict.fromkeys([0,1<<out]+[x for x,_ in c.most_common()]))
        mass=[Fraction(0),Fraction(0)]
        for x in proposal[:budget]:
            work+=1
            try:p=gap_amplitude_sq(circ,0,x,max_nodes=2500)
            except BudgetExceeded:continue
            mass[x>>out&1]+=p
            lo=max(lo,mass[1]);hi=min(hi,1-mass[0]);assert lo<=hi
            if lo>Fraction(1,2) or hi<Fraction(1,2):return lo,hi,work,len(inverse)
    return lo,hi,work,len(inverse)

def witness_bench():
    from bqp_experiment_v5 import witness_certificate
    # Different rotations/unsigned proposals, compared to R5.
    for n,d,seed in ((5,25,1620),(7,45,1621),(8,75,912),(10,75,1623)):
        g=[('H',q) for q in range(n)]+random_circuit(n,d,Random(seed))
        g+=[('CCX',0,1,n)]
        p=reference(g,n)[0]
        old,stats=witness_certificate(g,n,max_witnesses=24,max_nodes=2500)
        lo,hi,work,suffix=adaptive_witness(g,n)
        assert old[0]<=p<=old[1] and lo<=p<=hi
        print('WITNESS',seed,'p',float(p),'old',tuple(map(float,old)),'old_exact_attempts_successful',stats.work,
              'new',(float(lo),float(hi)),'attempts',work,'suffix',suffix,flush=True)
    # Planted rotation control: prepare targeted one-hot pattern then scramble
    # only nonoutput wires; reversing a commuting suffix restores concentration.
    for n in (12,20,40):
        g=[('X',q) for q in range(0,n,2)]+[('X',n)]
        g+=random_circuit(n,3*n,Random(1624+n))
        lo,hi,work,suffix=adaptive_witness(g,n)
        assert lo<=1<=hi and lo>Fraction(1,2)
        print('PLANTED witness',n,'interval',(float(lo),float(hi)),'attempts',work,'suffix',suffix,flush=True)

if __name__=='__main__':
    import sys
    if 'test' in sys.argv:tests()
    if 'bench' in sys.argv:bench()
    if 'learn' in sys.argv:learning_bench()
    if 'witness' in sys.argv:witness_bench()
