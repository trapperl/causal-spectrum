"""Independent finite checks for the three discovery arguments."""
import json
from itertools import combinations
from pathlib import Path
from random import Random
import sys
from . import block_bound as bb, overlap, pattern_lp as lp, reuse, weave
from .overlap_checks import graph
from .reuse_board import crossed
from .square_checks import exact


def shuffled(n,edges,t,seed):
    perm = Random(seed).sample(range(n),n)
    return graph(n,{(perm[i],perm[j]) for i,j in edges},t)


def covers():
    m = shuffled(169,weave.square_graph(True),53,42)
    assert not overlap.counting(m)
    c = reuse.discover(m,budget=None)
    assert reuse.check(m,c) and (c[0],len(c[1]))==(2,26)
    print('diagonals, shuffled, 26 groups, cover 2, cost 104 < 106')
    assert not reuse.check(m,[2,c[1][:-1]])
    assert not reuse.check(m,[1,[[1,[0]*13]]])
    assert reuse.discover(m,budget=0) is None
    m.target = 52
    assert not reuse.check(m,c)
    # Feasible 8-request control for the strip test.
    good = (0,2,4,6,14,21,23,25)
    assert crossed().isdisjoint(combinations(good,2))
    # New conflicts create extra maps and makes their coverage uneven.
    # The optional rationalized cover must continue to work.
    edges = crossed()|{(0,2),(0,3),(1,3)}
    m = graph(26,edges,9)
    assert len(reuse.images(reuse.pattern(),m,None))==262
    assert not reuse.discover(m,budget=None)
    fit = reuse.discover(m,budget=None,numeric=True)
    assert reuse.check(m,fit)
    print('262 maps after deduplication, reweighted cover',len(fit[1]),'terms, scale',fit[0])


def profiles():
    rng = Random(2326)
    b = 3
    W = 3
    def table(n,edges,weights,bag):
        best = [0]*(1<<len(bag))
        for mask in range(1<<n):
            if any((mask>>x)&(mask>>y)&1 for x,y in edges):
                continue
            value = sum((W if i in bag else weights[i]) for i in range(n) if mask>>i&1)
            required = sum(1<<j for j,v in enumerate(bag) if mask>>v&1)
            for s in range(1<<len(bag)):
                if s&required==required:
                    best[s] = max(best[s],value)
        return best[0],tuple(x-best[0] for x in best)
    for trial in range(100):
        weights = [rng.randrange(W+1) for _ in range(7)]
        bag = list(range(b))
        a = {e for e in combinations(range(5),2) if rng.randrange(2)}
        d = {e for e in combinations([0,1,2,5,6],2) if rng.randrange(2)}
        base,p = table(5,a,weights,bag)
        other,q = table(7,d,weights[:3]+[0,0]+weights[5:],bag)
        assert table(7,a|d,weights,bag)==(base+other,lp.join(p,q,W))
        for i in range(3):
            gain,r = lp.forget(p,i,weights[i],W)
            assert table(5,a,weights,bag[:i]+bag[i+1:])==(base+gain,r)
            assert table(6,a,weights,bag[:i]+[5]+bag[i:])==(base,lp.introduce(p,i,W))
        for i,j in combinations(bag,2):
            assert table(5,a|{(i,j)},weights,bag)==(base,lp.edge(p,i,j))
    print('100 random boundary tables, all operations match brute force')


def programs(replay):
    path = Path(__file__).with_name('pattern_proofs.json')
    saved = json.loads(path.read_text()) if replay else {}
    for n,k,expected in [(5,1,2.5),(3,2,1),(5,2,2),(7,2,3)]:
        m = graph(n,weave.circular(n,(1,)),n//2+1)
        program = lp.compile_lp(m,k)
        key = f'{n}-{k}'
        if not replay:
            val,proof = lp.solve(m,program)
            assert abs(val-expected)<1e-7
            saved[key] = proof
        proof = saved[key]
        assert lp.verify(m,program,proof)
        assert not lp.verify(m,program,[proof[0]*2,proof[1]])
        print('cycle',n,'width',k,'states',program[1]-n,'inequalities',len(program[0]),
              'verified strict upper bound below',m.target)
    if not replay and '--save' in sys.argv:
        path.write_text(json.dumps(saved,separators=(',',':'))+'\n')


def blocks():
    rng = Random(719)
    for _ in range(100):
        a = [[rng.randint(-3,3) for i in range(6)] for j in range(6)]
        s = [[sum(x*y for x,y in zip(u,v)) for v in a] for u in a]
        s[-1][-1] -= rng.randrange(15)
        assert exact(s)==bb.positive(s)
    print('100 integer positivity tests agree with rational elimination')
    r = 16
    edges = {(i*r+a,j*r+b) for i,j in weave.layers(1)
             for a in range(r) for b in range(r) if a!=b}
    m = shuffled(13*r,edges,76,3451)
    power,proof = bb.discover(m,max_power=2)
    assert bb.check(m,proof) and proof[0]==1
    assert not bb.check(m,[0,proof[1]])
    g,h = proof[1][:2]
    for i in g[:2]:
        for j in h[:2]:
            m.adj[i].discard(j)
            m.adj[j].discard(i)
    assert not bb.check(m,proof)
    print('208 vertices, walk power',power,'13 groups, capacity <= 73, altered graph rejected')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    if '--replay' in sys.argv:
        programs(True)
    else:
        profiles()
        blocks()
        covers()
        programs(False)
