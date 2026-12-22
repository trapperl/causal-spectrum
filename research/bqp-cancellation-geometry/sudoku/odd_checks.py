"""Blind tests for odd-cycle discovery, overlap accounting, and lifting."""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
from random import Random
import sys

from . import balance,borrow,focus,joint,odd_layers as odd,phases,tight
from .borrow_checks import shuffle
from .capacity import scramble
from .joint_checks import graph
from .joint_family import chain,clebsch,disjoint
from .phase_checks import rejects
from .phase_family import board,petersen


def cycle(n):
    return n,[(i,(i+1)%n) for i in range(n)]


def cart(a,b):
    n,e = a
    m,f = b
    return n*m,([(i*m+k,j*m+k) for i,j in e for k in range(m)]+
                [(k*m+i,k*m+j) for i,j in f for k in range(n)])


def relabel(data,seed):
    n,e = data
    names = Random(seed).sample(range(n),n)
    return graph((n,[(names[i],names[j]) for i,j in e]))


def brute(h):
    """Independent checks by simple-cycle and subset enumeration."""
    n = len(h)
    shortest = n+1
    byedge = defaultdict(set)
    for i in range(n):
        todo = [(i,)]
        while todo:
            path = todo.pop()
            if len(path)>shortest:
                continue
            for j in h[path[-1]]:
                if j==i and len(path)%2:
                    if len(path)<shortest:
                        byedge.clear()
                        shortest = len(path)
                    for a,b in zip(path,path[1:]+(i,)):
                        byedge[tuple(sorted((a,b)))].update(path)
                if j>i and j not in path:
                    todo.append(path+(j,))
    parts = sorted({tuple(sorted(s)) for s in byedge.values()})
    best = max(a.bit_count() for a in range(1<<n) if all(
        not (a>>i&1 and a>>j&1) for i in range(n) for j in h[i]))
    return parts,best


def small():
    rng = Random(68012)
    for trial in range(300):
        n = rng.randrange(2,10)
        data = n,[p for p in combinations(range(n),2) if rng.random()<.38]
        h = graph(data)
        parts,best = brute(h)
        assert odd.layers(h)==parts
        caps = [joint.capacity(focus.induced(h,p)) for p in parts]
        g = odd.saturation(h,parts,caps)
        high = [joint.capacity(focus.induced(g,p)) for p in odd.components(g)]
        assert odd.improved(n,parts,caps,g,high)>=best
        assert not odd.refute(h,parts,best,joint.capacity)
        exact = odd.tree(h,parts,exact=True)
        assert exact is None or len(exact)==best
        if parts:
            for ans in (odd.tree(h,parts),odd.fold(h,parts),odd.assemble(h,parts,joint.capacity)):
                if ans is not None:
                    assert len(ans)<=best and all(not h[v]&ans for v in ans)
    print('300 small graphs, layers and bounds checked against exhaustive cycles and subsets')


def widths():
    for w in range(1,17):
        h = relabel(chain(4,w),1387+w)
        parts = odd.layers(h)
        assert len(parts)==4 and all(len(p)==16 for p in parts)
        proof = odd.refute(h,parts,21,joint.capacity)
        assert odd.check(h,21,proof,joint.verified_bound)
        assert not odd.check(h,20,proof,joint.verified_bound)
        out = odd.tree(h,parts)
        assert len(out)==20 and all(not h[v]&out for v in out)
    print('all 16 junction widths, four hidden layers recovered, exact maximum 20')
    for k in (43,44):
        r,b,_ = shuffle(disjoint(chain(4,5)[1]),k,2345)
        status,x,record = joint.solve(r,b,reduce=False,parity=False)
        assert joint.replay(r,b,record)==(status,x)
        if k==43:
            assert status=='unsat' and len(record['joint']['layers'])==4
            damaged = deepcopy(record)
            damaged['joint']['layers'][1][1]['cases'].pop()
            rejects(joint.replay,r,b,damaged)
        else:
            assert status=='sat' and borrow.valid(r,b,x)
        print('175 scrambled network rows, labels',k,status,'replayed')


def networks():
    for data,expected,maximum,extra in [
            (cart(clebsch(),clebsch()),32,80,False),
            (cart(petersen(),petersen()),20,34,True)]:
        n,edges = data
        rng = Random(n)
        rng.shuffle(edges)
        g = graph(disjoint(edges))
        bags = joint.groups(g)
        assert len(bags)==n
        h = joint.missing(len(g),bags)
        parts = odd.layers(h)
        assert len(parts)==expected
        assert all(sum(v in p for p in parts)==2 for v in range(n))
        cert = odd.refute(h,parts,maximum+1,joint.capacity)
        assert ('saturated' in cert)==extra
        assert joint.checked(g,n-maximum-1,cert) and not joint.checked(g,n-maximum,cert)
        if extra:
            assert odd.bound(n,parts,cert['layers'])==40
            assert [b for b,_ in cert['saturated']]==[4,4]
            damaged = deepcopy(cert)
            damaged['saturated'].pop()
            assert not joint.checked(g,n-maximum-1,damaged)
            assert joint.discover(g,n-maximum-1,bags,layers=False) is None
            assert joint.discover(g,n-maximum-1,bags)==cert
        else:
            assert len(odd.fold(h,parts))==80
        template = joint.layer_cover(g,n-maximum,bags)
        phases.verify(g,n-maximum,template)
        print(len(g),'conflict rows,',n,'groups,',expected,'overlapping layers, refuted',
              n-maximum-1,'constructed',n-maximum)
    for seed in range(10):
        h = relabel(cart(petersen(),petersen()),seed)
        ans = odd.assemble(h,odd.layers(h),joint.capacity)
        assert len(ans)==34 and all(not h[v]&ans for v in ans)
    print('10 shuffled Petersen products, pair filtering found 34 each time')
    # Counting distinct incident edges improves the local matrix bound.
    n,e = cart(cycle(9),cycle(9))
    h = graph((n,e))
    parts = odd.layers(h)
    assert len(parts)==18 and joint.capacity(graph(cycle(9)))==(4,{'degrees':True})
    opt = {i for i in range(n) if (i//9+i%9)%9 in (0,2,4,6)}
    assert len(opt)==36 and all(not h[v]&opt for v in opt)
    cert = odd.refute(h,parts,37,joint.capacity)
    assert odd.check(h,37,cert,joint.verified_bound)
    assert len(odd.witness(h,parts,36,joint.capacity))==36
    print('9-cycle product, degree bound and pair filtering give 36')
    # The uniform combination gives 18. Isolating one component gives 17.
    n,e = cart(cycle(5),petersen())
    h = graph((n,e))
    ps = odd.layers(h)
    cert = odd.refute(h,ps,18,joint.capacity)
    assert odd.check(h,18,cert,joint.verified_bound)
    assert not odd.check(h,17,cert,joint.verified_bound)
    loss = len(ps)-sum(c for c,_ in cert['saturated'])
    assert odd.bound(n,ps,cert['layers'],loss)==18
    assert odd.assemble(h,ps,joint.capacity) is None
    ans = odd.witness(h,ps,17,joint.capacity)
    assert len(ans)==17 and all(not h[v]&ans for v in ans)
    assert odd.check(h,18,dict(layers=cert['layers'],forest=True),joint.verified_bound)
    assert not odd.check(h,17,dict(layers=cert['layers'],forest=True),joint.verified_bound)
    # Independent dynamic program for the boundary case only.
    base = graph(petersen())
    options = [a for a in range(1024) if all(not (a>>i&1 and a>>j&1)
               for i in range(10) for j in base[i])]
    best = 0
    for x in options:
        scores = {x:x.bit_count()}
        for _ in range(4):
            scores = {y:y.bit_count()+max((v for z,v in scores.items() if not z&y),
                      default=-100) for y in options}
        best = max(best,max(v for z,v in scores.items() if not z&x))
    assert best==17
    print('mixed product, certified 17, automatically recovered a ring, matched independent DP')
    h = relabel(cart(cycle(9),petersen()),5231)
    ps = odd.layers(h)
    cert = odd.refute(h,ps,32,joint.capacity)
    assert odd.check(h,32,cert,joint.verified_bound)
    assert len(odd.tree(h,ps,exact=True))==31
    assert not odd.check(h,31,cert,joint.verified_bound)
    assert len(odd.witness(h,ps,31,joint.capacity))==31
    print('nine Petersen layers, ring DP certified and constructed 31')
    h = graph(cart(cycle(17),cycle(17)))
    ps = odd.layers(h)
    cert = odd.refute(h,ps,137,joint.capacity)
    assert odd.check(h,137,cert,joint.verified_bound)
    assert odd.tree(h,ps) is None and odd.assemble(h,ps,joint.capacity) is None
    assert len(odd.fold(h,ps) or [])<136
    found = odd.witness(h,ps,136,joint.capacity)
    assert len(found)==136 and all(not h[v]&found for v in found)
    opt = {i for i in range(289) if (i//17+i%17)%17 in range(0,16,2)}
    assert len(opt)==136 and all(not h[v]&opt for v in opt)
    print('17-cycle product, certified upper bound 136, automatic rotation constructed 136')


def strip(write):
    path = Path(__file__).with_name('odd_proof.json')
    args,truth = scramble(board(disjoint(cart(cycle(5),(2,[(0,1)]))[1]),5),57401)
    def run(equations):
        assert not tight.deductions(equations)[0]
        return joint.deductions(equations)
    ans,joined,certs = balance.strip(*args,deduce=run)
    assert ans==truth and len(certs)==1
    if write:
        path.write_text(json.dumps(certs[0],separators=(',',':'))+'\n')
    guard,record = json.loads(path.read_text())
    eqs = tuple(joined.values())
    assert len(record['joint']['layers'])==2
    assert borrow.replay_guard(eqs,guard,record)[0]=='unsat'
    record['joint']['layers'][0][0] = 1
    rejects(borrow.replay_guard,eqs,guard,record)
    holes,rows,cols = args
    left,right = defaultdict(set),defaultdict(set)
    for (i,j),v in ans.items():
        assert v not in left[i] and v not in right[j]
        left[i].add(v)
        right[j].add(v)
    assert left==rows and right==cols
    print('compressed Sudoku verified',len(ans),'missing digits, replayed proof, rejected tampering')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    small()
    widths()
    networks()
    strip('--write' in sys.argv)
