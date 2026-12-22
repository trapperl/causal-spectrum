"""Discovery is blind to graph names. Only these tests know the construction."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from random import Random
import json
import sys

from . import balance,borrow,focus,focus_weights as weights,phases,tight
from .borrow_checks import shuffle
from .capacity import scramble
from .focus_family import attached,petals,weave,wheel
from .moment_checks import relabel
from .phase_checks import grids,rejects,solutions
from .phase_family import board,guarded,polarity


def small():
    rng = Random(529)
    stats = Counter()
    for trial in range(200):
        n,k = rng.randrange(3,7),3+trial%2
        edges = [(i,j) for i,j in combinations(range(n),2) if rng.random()<.5]
        rows,bad,_ = shuffle((n,edges),k,trial)
        if trial%3==0:
            a,b = rng.sample(range(n),2)
            x,y = rng.choice(rows[a]),rng.choice(rows[b])
            bad[x].add(y)
            bad[y].add(x)
        truth = solutions(rows,bad)
        s,x,c = focus.solve(rows,bad,budget=8)
        assert focus.replay(rows,bad,c)==(s,x)
        assert s!='sat' or x in truth
        assert s!='unsat' or not truth
        stats[s] += 1
        g = borrow.adjacency(rows,bad)
        membership = Counter(pair for part in focus.blocks(g) for pair in combinations(part,2)
                             if pair[1] in g[pair[0]])
        assert membership==Counter((i,j) for i,nb in enumerate(g) for j in nb if i<j)
        if all(len(bad[v]&set(rows[j]))==1 for i,r in enumerate(rows) for v in r for j in g[i]):
            w = weights.search(g,k,12)
            assert w is None or (not truth and weights.verify(g,k,w))
    print('200 small networks checked exhaustively',dict(stats))
    # Independently check all directions returned by fraction-free elimination.
    for _ in range(500):
        n = rng.randrange(1,10)
        coords = weights.coordinates([set(range(n))-{i} for i in range(n)])
        w = [rng.randint(-8,8) for _ in coords]
        for i in range(n):
            w[i] += rng.randrange(1,25)
        v = weights.witness(n,coords,w)
        if v is not None:
            assert any(v) and sum(x*v[i]*v[j]*(1 if i==j else 2)
                                  for x,(i,j) in zip(w,coords))<=0
        else:
            from .squares import positive
            a = [[0]*n for _ in range(n)]
            for (i,j),x in zip(coords,w):
                a[i][j] = a[j][i] = x
            assert positive(a)
    print('500 integer matrix checks')
    # Two matching edges plus four partial restrictions look like K4 at
    # row level, but they admit a solution. Reject the forged square proof.
    rows,bad,_ = shuffle((4,[(0,1),(2,3)]),3,136)
    graph = borrow.adjacency(rows,bad)
    for i,j in combinations(range(4),2):
        if j not in graph[i]:
            x,y = rows[i][0],rows[j][0]
            bad[x].add(y)
            bad[y].add(x)
    assert solutions(rows,bad) and phases.positive(borrow.adjacency(rows,bad),3)
    rejects(focus.check,rows,bad,{'subset':[0,1,2,3]})


def weighted(write):
    r,b,_ = shuffle(wheel(),3,114)
    g = borrow.adjacency(r,b)
    assert len(list(focus.blocks(g)))==1
    assert not any(phases.positive(focus.induced(g,part),3) for k in range(1,10)
                   for part in combinations(range(9),k))
    assert focus.discover(r,b,budget=0)=={'maps':[]}
    assert weights.find(g,3,1) is None
    s,x,c = focus.solve(r,b)
    proof = c['focus']
    assert s=='unsat' and len(proof['subset'])==8
    assert set(range(9))-set(proof['subset'])=={i for i in range(9) if len(g[i])==2}
    focus.check(r,b,proof)
    for key in ['subset','weights']:
        wrong = deepcopy(proof)
        if key=='subset':
            wrong[key][1] = wrong[key][0]
        else:
            wrong[key][0] += 1
        rejects(focus.check,r,b,wrong)
    wrong = deepcopy(proof)
    wrong['weights'] = [-x for x in proof['weights']]
    rejects(focus.check,r,b,wrong)
    print('wheel, old square failed on all 511 nonempty subsets, weighted proof on 8 of 9 rows')
    raw,truth = guarded(wheel(),3)
    eqs,_ = relabel(raw,Random(5093),len(truth))
    assert not tight.deductions(eqs)[0]
    fixed,joined,certs = focus.deductions(eqs)
    assert len(fixed)==len(truth) and len(certs)==1 and 'weights' in certs[0][1]['focus']
    assert all(sum(fixed[abs(x)]==(x>0) for x in g)==1 for g in eqs)
    print('shuffled signed equations, grouping fixed 0, weighted test fixed',len(fixed))
    # Verify the same pattern from the compressed Sudoku input.
    args,answer = scramble(board(wheel(),3),410)
    got,joined,certs = balance.strip(*args,deduce=focus.deductions)
    assert got==answer and len(certs)==1
    path = Path(__file__).with_name('focus_wheel.json')
    if write:
        path.write_text(json.dumps(certs[0],separators=(',',':'))+'\n')
    guard,cert = json.loads(path.read_text())
    assert 'weights' in cert['focus'] and len(cert['focus']['subset'])==8
    assert borrow.replay_guard(tuple(joined.values()),guard,cert)==('unsat',None)
    print('wheel strip verified',len(got),'digits, weighted proof replayed')


def combine():
    rows,bad,_ = shuffle(petals(24),3,1)
    g = borrow.adjacency(rows,bad)
    assert phases.template(g,3) is None
    s,x,c = focus.solve(rows,bad)
    assert s=='sat' and borrow.valid(rows,bad,x)
    assert focus.replay(rows,bad,c)==(s,x)
    small,keep,lift = phases.project(rows,bad,c['phase']['maps'])
    assert len(small)==2 and len(solutions(small,bad))==6
    for pair in solutions(small,bad):
        assert borrow.valid(rows,bad,lift(pair))
    print('whole template missed, joined',len(list(focus.blocks(g))),
          'blocks,',len(rows),'rows reduced to 2, all six inputs lift')
    # All 2-subsets of seven, adjacent when disjoint. A strict vector
    # coloring exists even though four ordinary colors do not suffice.
    pairs = list(combinations(range(7),2))
    graph = 21,[(i,j) for i,j in combinations(range(21),2) if not set(pairs[i])&set(pairs[j])]
    r,b,_ = shuffle(graph,4,15)
    a = borrow.adjacency(r,b)
    assert weights.search(a,4,50) is None and focus.discover(r,b)=={'maps':[]}
    print('21-row obstruction to every weighted square certificate')


def hidden(q,k,graph,layered,seed):
    rows,bad,_ = shuffle(graph,k,seed)
    g = borrow.adjacency(rows,bad)
    blocks = list(focus.blocks(g))
    assert focus.obstructed(g,k,focus.direction(g))
    if k==4:
        assert phases.stalled(rows,bad)
    if layered:
        assert len(blocks)==1 and len(set(map(len,g)))==1
    else:
        assert len(blocks)==3
    s,x,c = focus.solve(rows,bad)
    assert s=='unsat' and x is None and 'weights' not in c['focus']
    part = c['focus']['subset']
    sub = focus.induced(g,part)
    assert len(part)==q*(q-1)//2 and all(len(nb)==(q+1)//2 for nb in sub)
    assert focus.replay(rows,bad,c)==(s,x)
    rejects(focus.check,rows,bad,{'subset':part[:2]})
    print('woven' if layered else 'attached',len(rows),'rows,',len(blocks),
          'blocks, whole test blocked, certified',len(part),'rows')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    small()
    combine()
    weighted('--write' in sys.argv)
    hidden(17,3,attached(17,2),False,55)
    hidden(17,3,weave(polarity(17)),True,56)
    grids(focus.deductions,'focus')
    if '--large' in sys.argv:
        hidden(37,4,attached(),False,9920)
        hidden(37,4,weave(polarity(37)),True,9920)
