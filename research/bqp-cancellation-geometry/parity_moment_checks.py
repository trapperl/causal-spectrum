"""Replay with python parity_moment_checks.py. Exact rational arithmetic."""
from fractions import Fraction as F
from random import Random
from itertools import combinations
from collections import Counter
from parity_moment import bound, coupled_bound, classify
from bqp_experiment_v5 import reference
from switch_checks import couple
from switch_readout import decide as prior


def swap(c,a,b):
    return [('CX',a,b),('CCX',c,b,a),('CX',a,b)]


def instance(source,s,pairs=0,*,rate=2,flip=False,layers=7,twist=True):
    """rate is the reciprocal of the active probability. All source wires precede d."""
    d=max({s}|{q for g in source for q in g[1:]})+1
    g=list(source)
    data=list(range(d,d+3+2*pairs))
    a,b,c,t,u,v=range(data[-1]+1,data[-1]+7)
    # The default triple is 110. Active triple is a,b,a xor b xor s.
    g.extend([('X',d),('X',d+1),('H',a),('H',b),
              ('CX',a,c),('CX',b,c),('CX',s,c)])
    if rate==4:
        g.extend([('H',u),('H',v),('CCX',u,v,t)])
    elif rate==2:
        g.append(('H',t))
    elif rate==1:
        g.append(('X',t))
    else:
        raise ValueError(rate)
    for src,q in zip((a,b,c),data):
        g.extend(swap(t,src,q))
    for i in range(pairs):
        x,y=d+3+2*i,d+4+2*i
        g.extend([('H',x),('X',y),('CX',x,y)])
    # A connected chain of coherent controlled exchanges. Each control is fresh.
    aux=v+1
    for i,j in zip(data,data[1:]):
        for _ in range(layers):
            g.append(('H',aux))
            g.extend(swap(aux,i,j))
            aux+=1
    neg=set(data[1::3]) if twist else set()
    for q in sorted(neg):
        g.append(('X',q))
    # Read out the parity in place. Make the output convention independent of pairs.
    g.extend(('CX',q,d) for q in data[1:])
    if (len(neg)+pairs+int(flip))%2:
        g.append(('X',d))
    return g,d



def prior_misses():
    for f in (0,1):
        g=[('H',0),('H',1),('CCX',0,1,2)]+[('CX',2,j) for j in range(3,7)]+[('X',2)]*f
        h,o=couple(3,g,2)
        assert prior(h,o)[0] is None
        lo,hi,witness=coupled_bound(h,o)
        p=reference(h,o)[0]
        assert lo<p<hi and classify(lo,hi)==('YES' if f else 'NO')
        print('prior miss',len(h),'interval',lo,hi,classify(lo,hi),'independent p',p,witness)


def check_local_laws():
    # For each fixed source output, collect probabilities on the measured triple.
    for rate in (1,2,4):
        laws=[]
        for s in (0,1):
            d=Counter({(1,1,0):F(rate-1,rate)})
            for a in (0,1):
                for b in (0,1):
                    d[a,b,a^b^s]+=F(1,4*rate)
            assert sum(v for x,v in d.items() if sum(x)%2)==F(s,rate)
            assert sum((sum(x)-2)**2*v for x,v in d.items())==F(1,rate)
            laws.append(d)
        for i,j in combinations(range(3),2):
            for a in (0,1):
                for b in (0,1):
                    assert sum(v for x,v in laws[0].items() if x[i]==a and x[j]==b)==sum(
                        v for x,v in laws[1].items() if x[i]==a and x[j]==b)
        print('active fraction',F(1,rate),'identical pair laws, parity extremes 0 and',F(1,rate))


def check_random():
    rng=Random(45991)
    counts=Counter()
    for j in range(240):
        n=rng.randrange(3,8)
        gates=[]
        for _ in range(rng.randrange(6,20)):
            op=rng.choice(['H','H','X','CX','CCX'])
            gates.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        o=rng.randrange(n)
        for i in rng.sample([i for i in range(n) if i!=o],rng.randrange(n)):
            gates.append(('CX',i,o))
        p=reference(gates,o)[0]
        a,b,_=bound(gates,o,width=3,free_limit=3)
        assert 0<=a<=p<=b<=1,(gates,o,a,p,b)
        label=classify(a,b)
        if p<=F(1,3):
            assert label in ('NO','UNRESOLVED')
        elif p>=F(2,3):
            assert label in ('YES','UNRESOLVED')
        else:
            counts['gap']+=1
            continue
        counts[label]+=1
        if label!='UNRESOLVED' and a!=b:
            counts['nonpoint']+=1
    print('240 seeded random circuits, all intervals valid',dict(counts))


def check_family():
    src=[('H',0),('H',1),('CCX',0,1,2)]
    # Smaller versions for independent statevector checks, with fewer fresh controls.
    cases=0
    for source,s in [([],0),([('X',0)],0),(src,2),(src+[('H',2),('CX',0,2)],2)]:
        p=reference(source,s)[0]
        for r in (1,2,4):
            for f in (False,True):
                for pairs in (0,1):
                    g,o=instance(source,s,pairs,rate=r,layers=1,flip=f)
                    q=reference(g,o)[0]
                    assert q==(1-p/r if f else p/r)
                    lo,hi,_=bound(g,o)
                    assert lo<=q<=hi
                    cases+=1
    print(cases,'small statevector cases verified')
    # Use the same unknown source width and change the prefix internally.
    rng=Random(102719)
    source=[]
    for j in range(100):
        op=rng.choice(['H','H','CX','CCX'])
        source.append((op,*rng.sample(range(20),{'H':1,'CX':2,'CCX':3}[op])))
    source.append(('H',19))
    for r in (2,4):
        for pairs in (0,4,16):
            for f in (False,True):
                g,o=instance(source,19,pairs,rate=r,flip=f)
                # Shuffle wire labels without changing the computation.
                labels=sorted({q for gate in g for q in gate[1:]})
                perm=dict(zip(labels,rng.sample(labels,len(labels))))
                h=[(op,*(perm[q] for q in qs)) for op,*qs in g]
                a,b,stats=bound(h,perm[o],free_limit=1)
                assert (a,b)==((1-F(1,r),1) if f else (0,F(1,r)))
                assert stats['cut']>=len(source) and stats['free']==stats['gram_terms']==1
                assert len(stats['weights'])==3+2*pairs
                print('active',F(1,r),'gates',len(g),'wires',len(labels),'counted',3+2*pairs,
                      'interval',a,b,classify(a,b),'skipped',stats['cut'],'gates,',
                      stats['terms'],'count terms,',stats['tries'],'candidates')
    for s in (0,1):
        g,o=instance([('X',0)]*s,0,1,rate=1)
        a,b,stats=bound(g,o)
        print('always active, source',s,'interval',a,b,'actual',s)
        assert (a,b)==(0,1)


if __name__=='__main__':
    prior_misses()
    check_local_laws()
    check_random()
    check_family()
