"""Reproduce with python projection_influence_checks.py. Exact small simulators."""
from fractions import Fraction as F
from random import Random
from collections import Counter
from bqp_experiment_v5 import reference
from projection_influence import decide, extract
from surviving_controls import reduce_controls, decide_by_mass


def boundary(rounds=4, control=False):
    """Five of eight labels pass the B test. A accepts the uniform state."""
    a,b,c,work,flag,minus,out,s,helper = range(9)
    g = [('H',a),('H',b),('H',c),('X',minus),('H',minus)]
    # Mark rejection on 101,110,111 (a AND (b OR c)). For A mark nonzero.
    def mark(kind):
        if kind=='B':
            return [('CCX',a,b,flag),('CCX',a,c,flag),('CCX',b,c,work),
                    ('CCX',a,work,flag),('CCX',b,c,work)]
        return [('H',q) for q in (a,b,c)]+[('X',q) for q in (a,b,c,flag)]+[
                ('CCX',a,b,work),('CCX',work,c,flag),('CCX',a,b,work)]
    for i in range(rounds):
        y = 9+i
        gates = mark('B' if i%2==0 else 'A')
        g += gates + [('H',y)]
        if control:
            g += [('CCX',s,flag,helper),('CCX',helper,y,out),('CCX',s,flag,helper)]
        else:
            g += [('CCX',flag,y,out)]
        if i+1<rounds:
            g += [('CX',flag,minus)]
        g += gates[::-1]
    return g,out,s


def test_boundary():
    for i in range(1,5):
        g,o,s = boundary(i)
        p = reference(g,o)[0]
        ans = decide(g,o)
        assert ans['lower']<=p<=ans['upper']
        if i==4:
            assert p==F(687,1024) and ans['label']=='UNRESOLVED'
        print('Turning example, tests / p / bound status',i,p,ans['label'])
    g,o,s = boundary(control=True)
    for prep,q in [([],0),([('X',s)],1),([('H',s)],F(1,2))]:
        assert reference(prep+g,o)[0]==F(687,1024)*q
    lo = F(1,3)
    for _ in range(5):
        lo = 3*lo**2-2*lo**3
    assert lo*F(687,1024)<F(1,3) and (1-lo)*F(687,1024)>F(2,3)
    print('Controlled version verified at q = 0, 1, 1/2. Five majority levels pass both thresholds.')



def distinct(n,flip=0):
    # An enabled first-zero readout. Conditional on just the n private masks,
    # all 2**n output probabilities are different.
    out,enable,prev = 0,1,2
    g = [('H',enable),('X',enable),('CX',enable,prev)]
    masks = []
    for i in range(n):
        z,nxt,b,y = range(3+4*i,7+4*i)
        g += [('H',z),('X',z),('CCX',prev,z,nxt),('CX',prev,b),('CX',nxt,b)]
        prev = nxt
        masks.append((y,b))
    for y,b in masks:
        g += [('H',y),('CCX',y,b,out)]
    return g+[('X',out)]*flip,out


def test_distinct():
    for n in (1,2,3,4,8,32,128,256):
        for flip in (0,1):
            g,o = distinct(n,flip)
            ans = decide(g,o)
            assert ans['label']==('YES' if flip else 'NO')
            assert ans['tests']==n and ans['starts']==[0]
            if n<=4:
                p = (1-F(1,1<<n))/4
                assert reference(g,o)[0]==(1-p if flip else p)
            if not flip and n in (8,32,128,256):
                r,c = reduce_controls(g,o)
                assert len(c['polys'])==n and not c['removed']
                old = decide_by_mass(g,o)
                assert old['label']=='UNRESOLVED'
                print('Distinct family, masks / earlier rank / new blocks / bound / label',
                      n,len(c['polys']),len(ans['starts']),ans['upper'],ans['label'])


def direct_sign(g,o):
    # Independent overlap evaluation for the small recognized cases.
    # Only these small tests enumerate which side receives each projection.
    stream,flip,n = extract(g,o)
    import collections
    def move(state,gate):
        op,*controls,t = gate
        out = collections.defaultdict(int)
        q = 1<<t
        for k,v in state.items():
            if op=='H':
                out[k & ~q] += v
                out[k | q] += -v if k & q else v
            elif op=='TEST':
                if not k & q:
                    out[k] += v
            else:
                out[k^q if all(k & (1<<i) for i in controls) else k] += v
        return out
    targets = sorted({g[2] for g in stream if g[0]=='TEST'})
    total = F()
    for mask in range(1<<len(targets)):
        left = {t for i,t in enumerate(targets) if mask >> i & 1}
        x = y = {0:1}
        den = 1
        for g in stream:
            if g[0]!='TEST':
                x = move(x,g)
                y = move(y,g)
                if g[0]=='H':
                    den *= 2
            elif g[2] in left:
                x = move(x,g[:2])
            else:
                y = move(y,g[:2])
        total += F(sum(v*y.get(k,0) for k,v in x.items()),den)
    return (-1)**flip * total/(1<<len(targets))


def test_random():
    rng = Random(51277)
    totals = Counter()
    for cliff in (True,False):
        for i in range(350):
            n = rng.randint(3,5)
            k = rng.randint(1,7)
            out = n+k
            g = []
            for j in range(k):
                for _ in range(rng.randint(1,7)):
                    op = rng.choice(['H','H','X','CX']+([] if cliff else ['CCX','CCX']))
                    g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
                t = rng.choice([out,out+1])
                g += [('H',n+j),('CCX',n+j,rng.randrange(n),t)]
            g += [('CX',out+1,out)]+[('X',out)]*rng.randrange(2)
            ans = decide(g,out)
            p = reference(g,out)[0]
            assert ans['recognized'] and ans['tests']==k
            assert direct_sign(g,out)==1-2*p,(g,out,extract(g,out),p,direct_sign(g,out))
            assert ans['lower']<=p<=ans['upper'],(g,p,ans)
            if abs(1-2*p)>=F(1,3):
                label = 'NO' if p<F(1,2) else 'YES'
                assert ans['label'] in (label,'UNRESOLVED')
                if cliff:
                    assert ans['label']==label
                totals[cliff,'promised']+=1
                totals[cliff,'decided']+=ans['label']==label
            totals[cliff,'unknown']+=ans['label']=='UNRESOLVED'
        print('Random mask circuits, Clifford data only' if cliff else 'Random mask circuits, CCX data allowed',
              'total / promised / decided among promised / abstentions overall',350,
              totals[cliff,'promised'],totals[cliff,'decided'],totals[cliff,'unknown'])


def test_controls():
    # Test axes +X, -Z, -X with initial +Z attain 5/8.
    g = []
    for i,ops in enumerate((['H'],['H','X'],['X','H','X'])):
        g += [(op,1) for op in ops]+[('H',i+2),('CCX',i+2,1,0)]
    ans = decide(g)
    assert reference(g)[0]==ans['upper']==F(5,8) and len(ans['forced'])==2
    print('Sharp three-block example, upper bound attained at',ans['upper'])
    for m in (4,5,12,256):
        g = []
        for i in range(m):
            g += [('H',1),('H',2+i),('CCX',1,2+i,0)]
        ans = decide(g)
        assert len(ans['forced'])==m-1
        assert ans['label']==('NO' if m==4 else 'GAP')
    # Storing three flips together or separately can change interference.
    for pattern,expected in [([1,1,1],F(3,8)),([1,2,1],F(5,16))]:
        g=[]
        for i,t in enumerate(pattern):
            g += [('H',0),('H',3+i),('CCX',3+i,0,t)]
        g += [('CX',2,1)]
        assert reference(g,1)[0]==expected and direct_sign(g,1)==1-2*expected
        a = decide(g,1)
        assert a['lower']<=expected<=a['upper']
    print('Separate accumulators regression, one target 3/8, two targets 5/16')
    # A reused mask would cancel two toggles deterministically. Reject its use.
    bad = [[('H',1),('CCX',1,2,0),('CCX',1,2,0)],
           [('H',1),('CCX',1,2,0),('H',0)],
           [('X',1),('CCX',1,2,0)]]
    assert all(not decide(g)['recognized'] for g in bad)
    print('Forced boundaries and rejection of unsupported inputs passed')


if __name__=='__main__':
    test_controls()
    test_boundary()
    test_distinct()
    test_random()
