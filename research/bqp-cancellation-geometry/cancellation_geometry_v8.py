"""Round 8: manufacture lower width by exact pivot contraction.
No branching or approximate truncation in the preprocessing.
"""
from collections import defaultdict
from random import Random
from time import perf_counter
from bqp_experiment_v5 import bitlist, decision_polynomial, random_circuit, reference
from cancellation_geometry_v6 import exact_from_residues, factor_width
from cancellation_geometry_v7 import profile, packed_frontier, cross_rank, brute
from fractions import Fraction

def pivots(f,v):
    occ=defaultdict(set)
    for m in f:
        for x in bitlist(m):occ[x].add(m)
    for x,ts in occ.items():
        g=frozenset(m^x for m in ts)
        nonlinear=0
        for m in g:
            if m.bit_count()>1:nonlinear|=m
        h=f-ts
        for y in g:
            if y.bit_count()!=1 or y&nonlinear:continue
            # Local symmetric differences avoid scanning the whole polynomial
            # for each candidate. Terms involving x have already been removed.
            r=g-{y};yt=occ[y]-ts
            changes=set()
            for m in yt:
                for z in r:
                    t=(m^y)|z
                    if t in changes:changes.remove(t)
                    else:changes.add(t)
            new=(h-yt)^changes
            yield x,y,frozenset(new),v^x^y


def simplify(f,v,mode=0,seed=0,max_degree=3,steps=500):
    rng=Random(seed)
    s=0
    history=[]
    for _ in range(steps):
        used=0
        for term in f:used|=term
        free=v&~used
        if free:s+=free.bit_count();v^=free
        if any(m.bit_count()==1 and all(k==m or not k&m for k in f) for m in f):
            return frozenset({1}),1,s,history # zero
        choices=[]
        for x,y,new,vv in pivots(f,v):
            if max(map(int.bit_count,new),default=0)>max_degree:continue
            # Width proxy: graph edges and maximum local incidence.
            count=sum(m.bit_count()==3 for m in new)
            if mode==0:score=(len(new),count,rng.random())
            elif mode==1:score=(count,len(new),rng.random())
            else:
                # Penalize neighborhoods with many connections.
                g=defaultdict(int)
                for m in new:
                    for b in bitlist(m):g[b]|=m^b
                score=(sum(z.bit_count()**2 for z in g.values()),len(new),rng.random())
            choices.append((score,new,vv))
        if not choices:break
        _,f,v=min(choices,key=lambda z:z[0])
        s+=1
        history.append((f,v,s))
    return f,v,s,history

def rank_target(f,v,seed=0,max_steps=150):
    rng=Random(seed);s=0;history=[]
    for step in range(max_steps):
        used=0
        for m in f:used|=m
        free=v&~used
        if free:s+=free.bit_count();v^=free
        order=list(bitlist(v))
        if not order:break
        if step%5==0:
            ranks=profile(f,order);cut=0
            cuts=[]
            for q,r in zip(order,ranks[1:]):
                cut|=q;cuts.append((r,cut))
            cuts=sorted(cuts,reverse=True)
            # Select distinct bottlenecks, separated by at least 8 surviving bits.
            hot=[]
            for _,cut in cuts:
                if all(((cut^c)&v).bit_count()>=8 for c in hot):
                    hot.append(cut)
                if len(hot)==4:break
        # Assess actual rank only on the best inexpensive pivot candidates.
        opts=[]
        for x,y,new,vv in pivots(f,v):
            if max(map(int.bit_count,new),default=0)>3:continue
            opts.append((len(new),rng.random(),x,y,new,vv))
        if not opts:break
        opts.sort(key=lambda a:a[:2])
        near=[a for a in opts if any(bool(a[2]&c)!=bool(a[3]&c) for c in hot)]
        shortlist=opts[:8]+near[:12]
        def score(a):
            new,vv=a[-2:]
            r=[cross_rank(new,c&vv) for c in hot]
            return max(r,default=0),sum(r),a[0],a[1]
        _,_,x,y,f,v=min(shortlist,key=score);s+=1
        history.append((f,v,s))
    return f,v,s,history

def test():
    rng=Random(82)
    for n in range(2,9):
        v=(1<<n)-1
        for _ in range(25):
            f=frozenset(m for m in range(1<<n) if m.bit_count()<=3 and rng.random()<.17)
            F,V,s,_=rank_target(f,v)
            # Independent brute force over arbitrary bit masks.
            g=sum((-1)**(sum(m&x==m for m in F)%2) for x in subassignments(V))
            assert (g<<s)==brute(f,v)
    print("PASS 175 randomized exact rank-targeted reduction checks",flush=True)

def subassignments(v):
    x=v
    while True:
        yield x
        if x==0:break
        x=(x-1)&v


def stress():
    n=16;rng=Random(2027)
    g=[('H',q) for q in range(12)]+random_circuit(n,270,rng)+[('CCX',3,10,n)]
    return g,n

def targeted_probe():
    g,n=stress();f,v,h=decision_polynomial(g,n)
    expected=reference(g,n)[0]
    print('baseline',v.bit_count(),len(f),factor_width(f,v),max(profile(f,list(bitlist(v)))),flush=True)
    for name,fn in [('size-based',lambda: simplify(f,v,0,0)),('rank-targeted',lambda: rank_target(f,v))]:
        t=perf_counter();F,V,s,history=fn()
        best_width=(factor_width(f,v),0,f,v,0)
        best_rank=(max(profile(f,list(bitlist(v)))),0,f,v,0)
        for i,(u,w,k) in enumerate(history):
            if i%5==4 or i==len(history)-1:
                width=factor_width(u,w);rank=max(profile(u,list(bitlist(w))))
                if width<best_width[0]:best_width=width,i+1,u,w,k
                if rank<best_rank[0]:best_rank=rank,i+1,u,w,k
        print(name,'preprocess seconds',perf_counter()-t, 'remaining',V.bit_count(),len(F),
              'best width',best_width[:2], 'best rank',best_rank[:2],flush=True)
        for kind,(metric,i,u,w,k) in [('width',best_width),('rank',best_rank)]:
            t=perf_counter()
            result,_,_=exact_from_residues(u,w,bit_bound=h//2-k)
            p=Fraction(1,2)-Fraction(result<<k,1<<(h//2+1))
            assert p==expected
            print('  ',kind,'selected variables',w.bit_count(),'terms',len(u),'width',factor_width(u,w),
                  'rank',max(profile(u,list(bitlist(w)))),'scale',k,'p',p,'solve sec',perf_counter()-t,flush=True)
def frontier_probe():
    g,n=stress();f,v,h=decision_polynomial(g,n)
    t=perf_counter();F,V,s,H=rank_target(f,v)
    r,i,u,w,k=min((max(profile(u,list(bitlist(w)))),i,u,w,k)
                  for i,(u,w,k) in enumerate(H) if i%5==4 or i==len(H)-1)
    print('rank',r,'variables',w.bit_count(),'pivot step',i+1,
          'preprocess+rank scan sec',perf_counter()-t,flush=True)
    t=perf_counter();result,sizes=packed_frontier(u,w,max_states=120000)
    print('frontier peak',max(sizes),'cuts',len(sizes)-1,'of',w.bit_count(),
          'solve sec',perf_counter()-t,flush=True)
    if result is not None:
        prob=Fraction(1,2)-Fraction(result<<k,1<<(h//2+1))
        assert prob==reference(g,n)[0]
        print('verified',prob,flush=True)
    else:print('unresolved',flush=True)

if __name__=='__main__':
    import sys
    if '--frontier' in sys.argv:frontier_probe()
    else:test();targeted_probe()

