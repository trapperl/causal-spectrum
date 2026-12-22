"""Blind checks of class discovery, lifted products, and the Sudoku interface."""
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
from random import Random
import sys

from . import balance,borrow,focus,joint,joint_slices,phases,tight
from .borrow_checks import shuffle
from .capacity import scramble
from .joint_family import chain,clebsch,disjoint,pairs,weighted
from .phase_checks import grids,rejects,solutions
from .phase_family import board,petersen


def graph(data):
    n,edges = data
    g = [set() for i in range(n)]
    for i,j in edges:
        g[i].add(j)
        g[j].add(i)
    return g


def small():
    rng = Random(6955)
    status = Counter()
    for _ in range(250):
        n,k = rng.randrange(3,7),rng.randrange(3,5)
        data = n,[e for e in combinations(range(n),2) if rng.random()<.55]
        r,b,_ = shuffle(data,k,rng.randrange(100000))
        truth = solutions(r,b)
        g = borrow.adjacency(r,b)
        bags = joint.groups(g)
        for mask in range(1<<n):
            if all(j not in g[i] for i,j in combinations(joint.indices(mask),2)):
                assert any(not mask&~s for s in bags)
        for i,j in combinations(range(n),2):
            cut = min(sum(1 for v in range(n) if a>>v&1 for u in g[v] if not a>>u&1)
                      for a in range(1<<n) if a>>i&1 and not a>>j&1)
            assert joint.linked(g,i,j,cut) and not joint.linked(g,i,j,cut+1)
        for t in range(2,n+1):
            a = joint.multiplier(g,t)
            assert (a is not None)==any(joint.direction(g,t,j) is None for j in range(2*n+1))
        for cut in {0,*[s.bit_count() for s in bags]}:
            model = joint.incidence(n,bags,cut)
            m,light,support = model
            w = [rng.randrange(8) for i in range(n)]
            lower,normal = joint.worst(k,model,w)
            assert lower==sum(x*y for x,y in zip(normal,w))
            cap = max((sum(w[v] for v in joint.indices(s)) for s in light),default=0)
            for y in range(1<<m):
                spare = k-m+y.bit_count()
                if spare>=0:
                    actual = sum(w[i] for i,s in enumerate(support) if y&s==s)
                    assert lower<=actual-spare*cap
        s,x,c = joint.solve(r,b)
        assert joint.replay(r,b,c)==(s,x)
        status[s] += 1
        if s=='sat':
            assert x in truth
        if s=='unsat':
            assert not truth
    print('250 small networks audited, all label classes covered, outcomes',dict(status))


def parity():
    rng = Random(3779)
    for trial in range(300):
        m = rng.randrange(1,8)
        ss = [rng.randrange(1,1<<m) for _ in range(rng.randrange(1,12))]
        controls,mask = joint_slices.solve(m,ss,m)
        best = max(y.bit_count() for y in range(1<<m) if all(y&s!=s for s in ss))
        assert mask.bit_count()==best and all(mask&s!=s for s in ss)
        rank = min(y.bit_count() for y in range(1<<m) if all((s&~y).bit_count()<=1 for s in ss))
        assert len(controls)==rank
    print('300 nonlinear covers, every optimum and minimum control rank verified')
    r,b,_ = shuffle(disjoint(petersen()[1]),6,0)
    g = borrow.adjacency(r,b)
    bags = joint.groups(g)
    assert joint.cover(g,6,bags) is None
    m,_,support = joint.incidence(len(g),bags,0)
    controls,mask = joint_slices.solve(m,support,6)
    assert m==10 and len(controls)==6 and mask.bit_count()==4
    s,x,c = joint.solve(r,b,reduce=False,parity=False)
    assert s=='sat' and borrow.valid(r,b,x)
    assert joint.replay(r,b,c)==(s,x)
    assert joint.checked(g,5,{'controls':controls})
    assert not joint.checked(g,6,{'controls':controls})
    rejects(joint_slices.optimum,m,support,controls[:-1])
    print('greedy missed, six shared parities gave a verified six-label assignment')


def families():
    for m in (6,7,8,10,13,20):
        for k in (m-3,m-2):
            r,b,_ = shuffle(pairs(m),k,7361+m)
            s,x,c = joint.solve(r,b,reduce=False,parity=False)
            assert joint.replay(r,b,c)==(s,x)
            if k==m-3:
                assert s=='unsat' and c['joint']['cut']==3
                g = borrow.adjacency(r,b)
                bags = joint.groups(g)
                sizes = Counter(h.bit_count() for h in bags)
                assert sizes=={3:m*(m-1)*(m-2)//6,m-1:m}
                if m==7:
                    assert focus.discover(r,b)=={'maps':[]}
                    assert joint.worst(k,joint.incidence(len(g),bags,3),[1]*len(g))[0]==3
            else:
                assert s=='sat' and borrow.valid(r,b,x)
        print('points',m,'rows',len(r),'groups',len(bags),'refuted',m-3,'constructed',m-2)
    rows,bad,_ = shuffle(weighted(),4,21)
    g = borrow.adjacency(rows,bad)
    bags = joint.groups(g)
    assert not any(joint.learn(len(g),4,joint.incidence(len(g),bags,cut),0)
                   for cut in {0,*[s.bit_count() for s in bags]})
    p = joint.discover(g,4,bags)
    assert max(p['weights'])>min(p['weights']) and joint.checked(g,4,p)
    print('22-row control, all uniform thresholds failed, learned weights',p['weights'])
    for i in range(1,5):
        g = graph(disjoint(chain(i)[1]))
        bags = joint.groups(g)
        assert len(bags)==16*i and all(len(nb)>=5 for nb in joint.missing(len(g),bags))
        cert = joint.discover(g,11*i-1,bags)
        if i==1:
            assert cert=={'cases':[4]*16} and joint.checked(g,10,cert)
        else:
            assert [bound for bound,p in cert['parts']]==[5]*i
            assert joint.checked(g,11*i-1,cert)
            wrong = deepcopy(cert)
            wrong['parts'].pop()
            assert not joint.checked(g,11*i-1,wrong)
        print('linked components',i,'rows',len(g),'refuted, maximum omissions',5*i)
    for width in (2,3,4):
        h = graph(chain(4,width))
        g = graph(disjoint(chain(4,width)[1]))
        bags = joint.groups(g)
        assert len(joint.pieces(h))==1 and len(joint.pieces(h,True))==4
        cert = joint.discover(g,43,bags)
        assert cert['split'] and joint.checked(g,43,cert)
        assert not joint.checked(g,43,dict(cert,split=False))
        print(width,'links per junction,',len(g),'rows, four parts recovered and refuted')
    h = graph(chain(4,5))
    g = graph(disjoint(chain(4,5)[1]))
    bags = joint.groups(g)
    assert len(joint.pieces(h,True))==1 and len(bags)==64
    assert joint.discover(g,43,bags,layers=False) is None
    cert = joint.discover(g,43,bags)
    assert 'layers' in cert and joint.checked(g,43,cert)
    assert joint.layer_cover(g,44,bags) is not None
    assert joint_slices.solve(64,joint.incidence(len(g),bags,0)[2],6) is None
    print('five links per junction, 175 rows, odd cycles refuted 43 and constructed 44')


def strips(write):
    path = Path(__file__).with_name('joint_proofs.json')
    records = {} if write else json.loads(path.read_text())
    for name,data,k,seed,kind in [
        ('pairs4',pairs(7),4,78,'weights'),
        ('pairs5',pairs(7),5,78,'witness'),
        ('unequal',weighted(),4,142,'weights'),
        ('petersen',disjoint(petersen()[1]),5,78,'square'),
        ('clebsch',disjoint(clebsch()[1]),10,78,'cases')]:
        args,truth = scramble(board(data,k),seed)
        active = kind=='witness'
        def run(equations):
            assert not tight.deductions(equations)[0]
            if active:
                assert not joint.deductions(equations)[0]
                return joint.construct(equations)
            return joint.deductions(equations)
        ans,joined,certs = balance.strip(*args,deduce=run)
        assert len(certs)==1 and ans.keys()==truth.keys() and (ans!=truth)==active
        if write:
            records[name] = json.loads(json.dumps(certs[0]))
        guard,record = records[name]
        eqs = tuple(joined.values())
        assert borrow.replay_guard(eqs,guard,record)[0]==('sat' if active else 'unsat')
        wrong = deepcopy(record)
        if active:
            p = wrong['phase']['maps'][0][1]
            p[:] = [0]*len(p)
        elif kind=='weights':
            w = wrong['joint'][kind]
            w[:] = [0]*len(w)
        elif kind=='cases':
            wrong['joint'][kind].pop()
        else:
            wrong['joint'][kind] = 0
        rejects(borrow.replay_guard,eqs,guard,wrong)
        holes,rows,cols = args
        left,right = defaultdict(set),defaultdict(set)
        for (i,j),v in ans.items():
            assert v not in left[i] and v not in right[j]
            left[i].add(v)
            right[j].add(v)
        assert left==rows and right==cols
        print(name,'verified',len(ans),'digits, changed',sum(v!=truth[p] for p,v in ans.items()))
    if write:
        path.write_text(json.dumps(records,separators=(',',':'))+'\n')
    print('five records replayed, five damaged records rejected')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    small()
    parity()
    families()
    strips('--write' in sys.argv)
    grids(joint.deductions,'joint')
