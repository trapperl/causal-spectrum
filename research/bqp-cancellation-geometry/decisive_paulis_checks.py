"""Native gate tests for decisive_paulis.py."""
from fractions import Fraction as F
from collections import Counter
from random import Random
from itertools import product
from bqp_experiment_v5 import reference, parity
from parity_moment_checks import instance, swap
from parity_moment import bound
from decisive_paulis import decisive,plan,interval,sweep,indispensable,isolated_choice


def example(width,m,flip=False,source=(),s=0):
    """Parity code and a disjoint quantum source followed by a coherent multiplexer.
    m is a power of two >=4. Source wires 0 through max(source,s) are reserved.
    """
    assert m>=4 and m & (m-1)==0 and width>=1
    start=1+max({s}|{q for g in source for q in g[1:]})
    g=list(source)
    code=list(range(start,start+width))
    extras=list(range(start+width,start+width+m-1))
    g.append(('H',extras[0]))
    g.extend(('CX',extras[0],q) for q in extras[1:])
    coin,aux,c,d,e,h=range(extras[-1]+1,extras[-1]+7)
    g.extend([('H',q) for q in (coin,aux,c,h)])
    g.extend([('CCX',coin,aux,d),('CCX',d,c,e)])
    g.extend(swap(e,h,code[0]))
    for q in code[1:]:
        g.extend([('H',q),('CX',q,code[0])])
    if flip:
        g.append(('X',code[0]))
    cut=len(g)
    flag=h+1
    address=list(range(flag+1,flag+1+m.bit_length()))
    g.append(('H',flag))
    g.extend(('H',q) for q in address)
    nxt=address[-1]+1
    def test(wire,axis,enable):
        if axis=='Z':
            g.append(('H',wire))
        g.append(('CCX',flag,enable,wire))
        if axis=='Z':
            g.append(('H',wire))
    # If address[0]=0 use the code parity, regardless of the remaining address.
    g.append(('X',address[0]))
    for q in code:
        test(q,'Z',address[0])
    g.append(('X',address[0]))
    for index in range(m):
        # One fresh AND ladder per address, left uncomputed. Address labels persist.
        inverted=[q for i,q in enumerate(address[1:]) if not index>>i&1]
        g.extend(('X',q) for q in inverted)
        enable=address[0]
        for q in address[1:]:
            g.append(('CCX',enable,q,nxt))
            enable=nxt
            nxt+=1
        g.extend(('X',q) for q in inverted)
        test(code[0],'X',enable)
        if index==0:
            test(s,'Z',enable)
        else:
            test(s,'X',enable)
            for q in extras[:index-1]:
                test(q,'Z',enable)
            test(extras[index-1],'X',enable)
    g.append(('H',flag))
    return g,flag,cut,code


def predicted(p,m,flip):
    return (1-(1-2*flip)*F(7,16)-(1-2*p)*F(1,16*m))/2


def source(t):
    return [('H',q) for q in range(1,2*t+1)] + [('CCX',2*i+1,2*i+2,0) for i in range(t)]


def small_tests():
    # Independent direct statevectors, including probabilities changed by discarded terms.
    cases=0
    for prefix,s in [([],0),([('X',0)],0),([('H',0)],0),(source(1),0)]:
        for flip in (False,True):
            g,o,cut,code=example(3,4,flip,prefix,s)
            p=reference(g,o)[0]
            assert p==predicted(reference(prefix,s)[0],4,flip)
            r=decisive(g,o,allow_exact=False)
            assert r['lower']<=p<=r['upper'] and r['label']==('YES' if flip else 'NO')
            cases+=1
    print('coherent selector reference cases',cases)
    rng=Random(42997)
    totals=Counter()
    for _ in range(200):
        n=rng.randrange(3,8)
        o=rng.randrange(n)
        g=[]
        for _ in range(rng.randrange(8,30)):
            gate=rng.choice(['H','H','X','CX','CCX','CCX'])
            g.append((gate,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[gate])))
        p=reference(g,o)[0]
        res=decisive(g,o,suffix_cap=128,prefix_cap=16)
        assert res['lower']<=p<=res['upper']
        if p<=F(1,3):
            assert res['label'] in ('NO','UNRESOLVED')
        elif p>=F(2,3):
            assert res['label'] in ('YES','UNRESOLVED')
        else:
            assert res['label'] in ('GAP','UNRESOLVED')
        if res['label']=='UNRESOLVED':
            totals['abstained']+=1
        elif res['minimum']<res['total']:
            totals['pruned']+=1
        else:
            totals['exact']+=1
    print('random interval regressions',dict(totals))


def parity_tests():
    for f in (0,1):
        g,o=instance([('X',0)]*f,0,1,rate=1)
        assert bound(g,o)[:2]==(0,1)
        v=decisive(g,o,prefix_cap=1)
        assert v['lower']==v['upper']==f
        print('previous miss',len(g),'gates, exact',v['lower'],'peak suffix',v['suffix_peak'])
    # The exact one-word route also works for longer parity chains.
    for f in (0,1):
        g,o=instance([('X',0)]*f,0,16,rate=1)
        v=decisive(g,o,prefix_cap=1)
        assert v['lower']==v['upper']==f
        print('larger parity',len(g),'gates, exact',v['lower'],'peak suffix',v['suffix_peak'])


def optimal_tests():
    assert plan({(1,0):F(1,3)})[0]==((1,0),)
    assert plan({(1,0):F(1,3)-F(1,2**60)})[0]==()
    assert plan({(1,0):F(1,2),(2,0):F(1,2)}) is None
    assert interval({(1,0):F(1,3)},{})['label']=='UNRESOLVED'
    # Exhaust every retained subset for these anticommuting examples.
    checked=0
    for m in range(1,9):
        axes=[(1<<i,(1<<i)-1) for i in range(m)]
        terms={p:F(m-j,2*m) for j,p in enumerate(axes)}
        while sum(c*c for c in terms.values())>1:
            terms={p:c*F(3,4) for p,c in terms.items()}
        keep,_=plan(terms)
        best=m
        for mask in range(1<<m):
            known={p:F() for j,p in enumerate(axes) if mask>>j&1}
            missing=sum(c*c for p,c in terms.items() if p not in known)
            if missing<F(1,9):
                best=min(best,len(known))
            assert (interval(terms,known)['label']=='UNRESOLVED')==(missing>=F(1,9))
            checked+=1
        assert len(keep)==best
    print('subset tests',checked,'and strict promise endpoints')


def selector_tests():
    rng=Random(1827)
    for width,m,t in [(5,4,1),(12,8,4),(32,16,32)]:
        for f in (False,True):
            g,o,cut,code=example(width,m,f,source(t),0)
            sites=sorted({q for step in g for q in step[1:]})
            perm=dict(zip(sites,rng.sample(sites,len(sites))))
            h=[(op,*(perm[q] for q in qs)) for op,*qs in g]
            v=decisive(h,perm[o],allow_exact=False)
            assert v['total']==m+1 and v['minimum']==1 and v['cut']==cut+1
            assert v['tail_squared']==F(1,4*m)
            assert v['label']==('YES' if f else 'NO')
            assert v['answers']=={(1<<perm[o],sum(1<<perm[j] for j in code)):F(7-14*f,8)}
            p=predicted((1-F(1,2**t))/2,m,f)
            assert v['lower']<=p<=v['upper']
            print('selector',len(h),'gates',len(sites),'wires',width,'code bits',
                  v['minimum'],'of',v['total'],'peak',v['suffix_peak'],v['prefix_peak'],
                  'interval',round(float(v['lower']),6),round(float(v['upper']),6),v['label'])
    for t in range(1,6):
        g,o,cut,code=example(3,4,False,source(t),0)
        valid=next((ts for j,ts in sweep(g,o,2000) if j==2*t),None)
        assert valid is not None and len(valid)==4**t
        # Source output is untouched before its first CCX. It is set to zero at that cut.
        print('unpruned source',t,'pairs, terms',len(valid))


def flat_tests():
    for t in range(2,6):
        # Here the accumulator bit is unrestricted at the cut, unlike the
        # source calculation. A preceding H makes that distinction explicit.
        g=[('H',0)]+source(t)
        terms=next(ts for j,ts in sweep(g,0,4**t) if j==2*t+1)
        assert len(terms)==4**t and set(map(abs,terms.values()))=={F(1,2**t)}
        selected=list(sorted(terms))[::2**t]
        s=[z for x,z in selected]
        den=2*4**t
        scores=[]
        def target(v):
            return (-1)**((v&1)+sum((v>>(2*i+1)&3)==3 for i in range(t)))
        for sign in (-1,1):
            probs=[]
            for v in range(den):
                tiny=sum(terms[0,b]*(-1)**parity(v&b) for b in s)
                probs.append((1+sign*(target(v)-tiny)/2)/den)
            assert min(probs)>=0 and sum(probs)==1
            assert all(sum(p*(-1)**parity(v&b) for v,p in enumerate(probs))==0 for b in s)
            scores.append(sum(p*target(v) for v,p in enumerate(probs)))
        assert scores[0]<=-F(1,3) and scores[1]>=F(1,3)
        print('flat',t,len(s),'hidden answers, opposite sign means',*scores)


def hidden_choice(prefix,output,width=5):
    """Three independent copies vote on which of two free parities to read."""
    n=1+max({output}|{q for g in prefix for q in g[1:]})
    vote=2*width+3*n
    last=vote+1
    g=[]
    controls=[]
    for j in range(3):
        shift=2*width+j*n
        g += [(op,*(q+shift for q in qs)) for op,*qs in prefix]
        controls.append(shift+output)
    a,b,c=controls
    g.extend([('CCX',a,b,vote),('CCX',a,c,vote),('CCX',b,c,vote)])
    for q in range(width):
        g += [('CX',q+width,last),('CCX',vote,q,last),('CCX',vote,q+width,last)]
    return g,last


def choice_tests():
    for flip in (False,True):
        src=source(1)+[('X',0)]*flip
        p=reference(src,0)[0]
        q=3*p*p-2*p*p*p
        for w in (1,5,17):
            g,o=hidden_choice(src,0,w)
            # Mark all free data as live before the suffix starts.
            before=[('H',j) for j in range(2*w)]
            Fcut=next(terms for i,terms in sweep(before+g,o,4096) if i==len(before))
            P=(0,(1<<w)-1)
            Q=(0,((1<<w)-1)<<w)
            assert Fcut=={P:q,Q:1-q}
            assert isolated_choice(Fcut)==(P if flip else Q,min(q,1-q))
            assert (Fcut[P]>F(1,3))==flip and (Fcut[Q]>F(1,3))!=flip
            for u,v in product((0,1),repeat=2):
                inp=[('X',0)]*u+[('X',w)]*v
                assert reference(inp+g,o)[0]==q*u+(1-q)*v
            print('hidden choice',w,'bits per parity, source',p,'coefficients',q,1-q)


if __name__=='__main__':
    parity_tests()
    optimal_tests()
    small_tests()
    selector_tests()
    flat_tests()
    choice_tests()
