"""Run python surviving_controls_checks.py in the research directory."""
from collections import Counter
from fractions import Fraction as F
from random import Random

from bqp_experiment_v5 import reference, local_rotation
from surviving_controls import (bits, clean, counts, decide_by_mass, periods, reduce_controls,
                                weighted_cases)


def prob(g,o):
    return reference(g,o)[0]


def signature(c,v):
    return sum((sum((c['features'][i] & v)==c['features'][i]
                    for i in bits(p)) & 1) << j for j,p in enumerate(c['polys']))


def fixed(g,o,fair,v):
    ones = {fair[j] for j in bits(v)}
    return prob([gate if gate[-1] not in fair else ('X',gate[-1])
                 for gate in g if gate[-1] not in fair or gate[-1] in ones],o)


def check(g,o):
    r,c = reduce_controls(g,o)
    fair = c['fair']
    m = len(fair)
    p = prob(g,o)
    assert prob(r,o)==p and len(r)<=len(g)
    if c['empty']:
        assert p==F(1,2)
    values, histogram = {}, Counter()
    den = 1 << m
    for y in range(den):
        u = signature(c,y)
        q = fixed(g,o,fair,y)
        assert values.setdefault(u,q)==q
        histogram[u] += 1
    assert sum(histogram[u]*values[u] for u in values)==den*p
    w,cases = weighted_cases(g,o,max_rank=10)
    assert den==w and len(cases)==len(values)
    for a,y,sub in cases:
        u = signature(c,y)
        assert histogram.pop(u)==a and values[u]==prob(sub,o)
    assert not histogram
    mass = decide_by_mass(g,o)
    assert mass['lower']<=p<=mass['upper']
    if abs(1-2*p)>=F(1,3):
        assert mass['label'] in ('UNRESOLVED', 'YES' if p>F(1,2) else 'NO')
    return p,c,r


def split(n,flip=False,dual=False):
    g = [('H',i) for i in range(n+1)]
    g += [('CCX',0,i,n+i) for i in range(1,n+1)]
    g += [('CX',n+i,n+1) for i in range(2,n+1)]
    s = n+1
    if dual:
        o,d = 4*n+2,4*n+1
        for j in range(n):
            a = 2*n+1+2*j
            g += [('H',a),('CX',a,a+1),('X',a),('X',a+1)]
        for j in range(n):
            a = 2*n+1+2*j
            g.append(('CCX',a,a+1,d))
        g += [('H',o),('H',d),('CCX',s,o,d),('H',d),('H',o)]
    else:
        o = s
    return g+[('X',o)]*flip,o


def pairs(n):
    d,b,o = 2*n,2*n+1,2*n+2
    g = [('H',i) for i in range(2*n)]
    g += [('CCX',2*i,2*i+1,d) for i in range(n)]
    g += [('H',b),('X',b),('CCX',b,d,o)]
    return g,o


def address(n):
    # Select y_i if the first 0 in an independent string occurs at i.
    # X after H keeps the fair state and makes these auxiliary controls data.
    o = 3*n+1
    g = [('H',i) for i in range(n)]
    g += [('X',2*n)]
    for i in range(n):
        z,prev,nxt = n+i,2*n+i,2*n+i+1
        g += [('H',z),('X',z),('CCX',prev,z,nxt),
              ('CCX',prev,i,o),('CCX',nxt,i,o)]
    return g,o


def algebra():
    for x in range(8):
        for z in range(8):
            _, terms = local_rotation('CCX',x,z,3)
            r = (x & 3) | (z & 4)
            predicted = {(x^(v&4),z^(v&3)) for v in range(8)
                         if (not v or r) and (r&v).bit_count()%2==0}
            assert predicted=={(u,v) for u,v,a in terms if a}
    rng = Random(316)
    for j in range(300):
        m = rng.randrange(1,7)
        features = [a for a in range(1,1<<m) if a.bit_count()<=2]
        polys = [rng.randrange(1<<len(features)) for _ in range(rng.randrange(1,6))]
        c = dict(features=features,polys=polys)
        vals = [signature(c,i) for i in range(1<<m)]
        predicted = {0}
        for v in periods(polys,features,m):
            predicted |= {u^v for u in predicted}
        assert predicted=={u for u in range(1<<m)
                           if all(vals[y]==vals[y^u] for y in range(1<<m))}
        freq = counts(polys,features,m,0,0)
        assert freq==[vals.count(i) for i in range(1<<len(polys))]
    print('64 local CCX support checks and 300 quadratic period and histogram tests passed')


def panels():
    rng = Random(42997)
    stats = Counter()
    for i in range(200):
        n = rng.randrange(3,8)
        o = rng.randrange(n)
        g = []
        for _ in range(rng.randrange(8,30)):
            op = rng.choice(['H','H','X','CX','CCX','CCX'])
            g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        p,c,r = check(g,o)
        if abs(1-2*p)>=F(1,3):
            stats['promised']+=1
            stats['fair']+=bool(c['fair'])
            stats['removed']+=bool(c['removed'])
            stats['beat']+=len(r)<len(clean(g,o))
    print('200 earlier circuits, promised / fair / removed / beat cleanup',
          *(stats[k] for k in ('promised','fair','removed','beat')))
    rng = Random(31109)
    stats = Counter()
    for i in range(500):
        m = rng.randrange(1,5)
        n = m+rng.randrange(3,6)
        o = rng.randrange(m,n)
        g = [('H',q) for q in range(m)]
        for _ in range(rng.randrange(10,36)):
            op = rng.choice(['H','H','X','CX','CCX','CCX','CCX'])
            t = rng.randrange(m,n)
            g.append((op,*rng.sample([q for q in range(n) if q!=t],
                                     {'H':0,'X':0,'CX':1,'CCX':2}[op]),t))
        p,c,r = check(g,o)
        stats['cases'] += 1 << len(c['fair'])
        stats['removed']+=bool(c['removed'])
        stats['beat']+=len(r)<len(clean(g,o))
        stats['promised']+=abs(1-2*p)>=F(1,3)
        if abs(1-2*p)>=F(1,3):
            mass = decide_by_mass(g,o)
            if mass['label'] in ['YES','NO']:
                stats['decided']+=1
                stats['partial']+=mass['unknown_mass']>0
    print('500 targeted random circuits, assignments / removed / beat cleanup / promised',
          *(stats[k] for k in ('cases','removed','beat','promised')))


    print('Targeted promised decisions by mass / with positive unknown mass',
          stats['decided'],stats['partial'])


def families():
    for flip in (False,True):
        for n in (2,3,4,5,8,32,64,128,256,1024):
            g,o = split(n,flip)
            r,c = reduce_controls(g,o)
            assert len(c['removed'])==n-1 and len(r)==3+flip
            expected = F(3 if flip else 1,4)
            assert prob(r,o)==expected
            if n<=8:
                assert prob(g,o)==expected
            if n<=4:
                check(g,o)
            if n==1024:
                print('Separate targets, n =',n,'gates',len(g),'->',len(r),'p',expected)
        for n in (2,3,4,8,16,32,64):
            g,o = split(n,flip,True)
            r,c = reduce_controls(g,o)
            assert len(c['removed'])==n-1 and len(r)==5*n+7+flip
            if n<=4:
                assert check(g,o)[0]==F(7 if flip else 1,8)
            if n==64:
                print('Interference, n =',n,'gates',len(g),'->',len(r),
                      'peak direction rows',c['peak'])
    for n in (1,2,3,4,8,16,64,128):
        g,o = pairs(n)
        r,c = reduce_controls(g,o)
        assert not c['removed'] and len(c['polys'])==1
        den,cases = weighted_cases(g,o)
        assert len(cases)==2 and den==1<<(2*n)
        expected = (1-F(1,1<<n))/4
        assert sum(w*prob(sub,o) for w,y,sub in cases)==den*expected
        if n<=3:
            assert check(g,o)[0]==expected
        for flip in (False,True):
            mass = decide_by_mass(g+[('X',o)]*flip,o)
            assert mass['label']==('YES' if flip else 'NO')
            assert mass['unknown_mass']==2*expected
        if n==128:
            print('Full polar rank, fair bits',2*n,'removed',len(c['removed']),
                  'weighted cases',len(cases),'child probabilities',
                  [str(prob(sub,o)) for w,y,sub in cases])
            print('Promised mass decisions, original / complement',
                  decide_by_mass(g,o)['label'],mass['label'],'without resolving the H case')
    for n in range(1,8):
        g,o = address(n)
        r,c = reduce_controls(g,o)
        assert not c['removed'] and len(c['polys'])==n
        assert len({fixed(g,o,c['fair'],v) for v in range(1<<n)})==1<<n
        if n<=4:
            check(g,o)
        if n==7:
            assert weighted_cases(g,o,max_rank=6) is None
    print('Distinct-probability construction checked n = 1..7, rank cap honored')


if __name__=='__main__':
    algebra()
    panels()
    families()
