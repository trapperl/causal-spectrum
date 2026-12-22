"""Run python influence_space_checks.py in the research directory."""
from collections import Counter
from fractions import Fraction as F
import gc
from random import Random
from bqp_experiment_v5 import reference
from joint_turns_checks import random_circuit, hidden_turns, boundary
from projection_influence import decide, extract
from influence_space import solve, depth_error, escape, mv, dot


def bench(generator,masked):
    c=Counter()
    for j,(g,o) in enumerate(generator):
        p=reference(g,o)[0]
        result=solve(g,o,masked=masked)
        assert result['lower']<=p<=result['upper']
        for h in result['history']:
            diff=abs(1-2*p-h['center'])
            assert diff<=h['error'] and diff<=h['pair_error']
            if h['disturbance'] is not None:
                assert diff<=depth_error(result['actions'],h['escape'])
                assert (1-p if extract(g,o)[1] else p)<=h['disturbance']
        c['total']+=1
        if abs(1-2*p)>=F(1,3):
            c['promised']+=1
            if result['label']!='UNRESOLVED':
                assert result['label']==('NO' if p<=F(1,3) else 'YES')
                c['solved']+=1
                c['inexact']+=result['lower']!=result['upper']
            else:
                retry=solve(g,o,masked=masked,rank_cap=16,exact=False)
                assert retry['lower']<=p<=retry['upper']
                print('Retry index',j,'p',p,'rank',retry['rank'],'result',retry['label'])
                c['extra']+=retry['label'] in ('YES','NO')
        if j%25==24:
            gc.collect()
    print('Masked' if masked else 'General reflection',
          'total / promised / decided at rank <= 8 / of these inexact / extra at <= 16',
          *(c[k] for k in ('total','promised','solved','inexact','extra')))


def masked_panel():
    rng=Random(51277)
    for cliff in [True,False]:
        for _ in range(350):
            yield random_circuit(rng,rng.randint(3,5),rng.randint(1,7),cliff)


def generic():
    rng=Random(42997)
    for _ in range(200):
        n=rng.randrange(3,8)
        o=rng.randrange(n)
        g=[]
        for i in range(rng.randrange(8,30)):
            op=rng.choice(['H','H','X','CX','CCX','CCX'])
            g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        yield g,o


def rare(b,flip=False):
    n=2**b
    g=[]
    for i in range(n):
        qs=list(range(2+i*b,2+(i+1)*b))
        base=2+n*b
        flag=base+b-1
        y=flag+i+1
        prep=[('H',q) for q in qs]
        prep+=([('H',1)] if i%2 else [])+[('X',1),('CCX',1,qs[0],base)]
        for j in range(1,b):
            prep.append(('CCX',base+j-1,qs[j],base+j))
        g+=prep+[('H',y),('CCX',flag,y,0)]+prep[::-1]
    return g+[('X',0)]*flip,0


def check_rare():
    for b in (2,3,4,5):
        g,o=rare(b)
        r=solve(g,o,rank_cap=1,node_cap=500000)
        assert r['upper']==F(3,7) and r['label']=='NO'
        # Exact independent two-dimensional contraction after averaging.
        m=1<<b
        u,v=F(1),F(0)
        for _ in range(m//2):
            u*=1-F(1,m)
            w=(u+v)/(2*m)
            u,v=u-w,v-w
        assert u>=F(1,3)
        if b==2:
            assert reference(g,o)[0]==(1-u)/2
            assert solve(*rare(b,True))['label']=='YES'
        print('Rare triggers',m,'gates',len(g),'old',decide(g,o)['label'],
              'rank',r['rank'],'bound',r['upper'],'nodes',r['nodes'])
        gc.collect()


def check_hidden():
    p0=F(110881,524288)
    p1=F(50059024049604593,72057594037927936)
    for flag,p in [(False,p0),(True,p1)]:
        g,o=hidden_turns(flag)
        ans=solve(g,o)
        assert ans['lower']==ans['upper']==p
        print('Hidden turns',flag,'gates',len(g),'rank',ans['rank'],'probes',ans['probes'],
              'p',p,ans['label'],'basis',[h['word'] for h in ans['history']])
        gc.collect()
    # Each frame is computed, tapped and undone. Move the middle to the front.
    ends=[2]
    for i,t in enumerate(g):
        if t[0]=='CCX' and t[-1]==o:
            ends.append(2*i-ends[-1])
    assert ends[-1]==len(g)
    a,b=ends[5],ends[17]
    ans=solve(g[:2]+g[a:b]+g[2:a]+g[b:],o)
    assert ans['lower']==ans['upper']==p0
    print('Same tests with middle first',ans['label'],'p',ans['lower'])
    g,o,_=boundary()
    r=solve(g,o,by_depth=True,exact=True)
    assert r['lower']==r['upper']==F(687,1024)
    print('Four tests, shortest-word search, rank',r['rank'],'p',r['lower'])
    for options in (dict(rank_cap=1),dict(node_cap=10),dict(work_cap=50)):
        r=solve(g,o,**options)
        assert r['lower']<=F(687,1024)<=r['upper'] and r['label']=='UNRESOLVED'
    print('Rank, node, and work caps abstained safely')


def transfer(d):
    """Exact scalar certificate for d conditional transfers, then a turn."""
    K=1<<(8*d-1).bit_length()
    r=1-F(1,K*K)
    a,b=F(1),r
    for j in range(1,2*K+1):
        if b*b<=r**j/(K*K):
            break
        a,b=b,2*r*b-r*a
    else:
        raise AssertionError('no angle reached')
    R=r**j-b*b
    u,v=F(1),F(15,16)
    for _ in range(2,13):
        u,v=v,F(15,16)*(2*v-u)
    assert R**d>=F(5,8) and v*R**d<-F(1,3)
    return K,j,2*d*(j+1)+12


def test_depth():
    for d in (1,2,4,8,16,32):
        K,j,m=transfer(d)
        assert m<=64*d*d+2*d+12
        print('Hidden depth',d,'K',K,'steps per link',j+1,'total tests',m)
    # Each projection averages consecutive coordinates. The first vector
    # outside the retained d coordinates is reached after d steps.
    d=24
    ops=[]
    for i in range(d):
        A=[[F(j==k) for k in range(d)] for j in range(d)]
        for j in range(i,min(d,i+2)):
            for k in range(i,min(d,i+2)):
                A[j][k]=F(1,2)
        L=[[F() for k in range(d)] for j in range(d)]
        if i==d-1:
            L[i][i]=F(1,4)
        ops.append((A,L))
    assert escape(ops)==d
    full=[F(1)]+[F(0)]*d
    small=full[:-1]
    order=list(range(d))+list(reversed(range(d)))
    for i in order:
        full[i]=full[i+1]=(full[i]+full[i+1])/2
        small=mv(ops[i][0],small)
    gap=abs(full[0]-small[0])
    assert 0<gap<=depth_error(len(order),d)<F(1,3)
    print('Depth cutoff on 48 projections, first missing depth',d,'sign difference',gap)


if __name__=='__main__':
    check_hidden()
    test_depth()
    check_rare()
    bench(generic(),False)
    bench(masked_panel(),True)
