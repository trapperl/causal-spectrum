"""Discovery, exhaustive difference controls and a solvable nonsymmetric case."""
from collections import Counter
from copy import deepcopy
from itertools import combinations,permutations,product
import json
from pathlib import Path
from random import Random
import sys

from . import bands,band_projection as bp,complete,margin_folding as mf,orbit_coordinates as oc
from .folding_checks import diagonal,scramble
from .phase_checks import rejects
from .sudoku_checks import valid


def system(q,sets,seed=None):
    rng = Random(seed)
    chart = [[(axis,i) for i in (rng.sample(range(q),q) if seed is not None else range(q))]
             for axis in range(3)]
    g = {}
    for (X,Y),support in zip(combinations(chart,2),sets,strict=True):
        for i,d in product(range(q),support):
            mf.edge(g,X[i],Y[(i+d)%q],1)
    return g,chart


def counts(g,chart):
    """Count invariant and unrestricted tables independently on tiny inputs."""
    need = oc.quotient(g,chart,len(chart[0]))
    r = len(chart[0])
    A,B,C = [[s for i,j,s in need if (i,j)==key] for key in combinations(range(3),2)]
    inv = sum({(b-a)%r for a,b in zip(A,p)}==set(C) for p in permutations(B))
    left = Counter((x,z) for x in chart[0] for z in chart[2] if z in g[x])
    right = Counter((y,z) for y in chart[1] for z in chart[2] if z in g[y])
    cells = [(x,y) for x in chart[0] for y in chart[1] if y in g[x]]
    def go(i):
        if i==len(cells):
            return 1
        x,y = cells[i]
        n = 0
        for z in chart[2]:
            if left[x,z] and right[y,z]:
                left[x,z] = right[y,z] = 0
                n += go(i+1)
                left[x,z] = right[y,z] = 1
        return n
    return inv,go(0)


def small():
    outcomes = Counter()
    checked = forced = 0
    for r in range(3,6):
        for k in range(1,r+1):
            for A,B,C in product(combinations(range(r),k),repeat=3):
                g,chart = system(r,(A,B,C))
                needs = oc.quotient(g,chart,r)
                if k<r:
                    invariant,full = counts(g,chart)
                    prime = 2 if r==4 else r
                    assert (full-invariant)%prime==0
                    checked += 1
                    forced += int(bool(full%prime))
                    exact = invariant>0
                else:
                    exact = any(sorted((e-d)%r for d,e in zip(A,p))==list(C)
                                for p in permutations(B))
                kernel = oc.parity(needs,r)
                if kernel:
                    assert exact
                    rec = dict(period=r,axes=chart,representatives=kernel[0])
                    assert mf.margins(oc.replay(g,rec))==g
                found = oc.line(needs,r) or kernel
                if found:
                    chosen,meta = found
                    proof = dict(period=r,axes=chart,representatives=chosen)
                    assert exact and mf.margins(oc.replay(g,proof))==g
                    outcomes[meta['method']] += 1
                elif exact:
                    outcomes['miss'] += 1
                else:
                    outcomes['no invariant cover'] += 1
    assert not outcomes['miss']
    print(checked,'count congruences checked,',forced,'nonzero residues')
    print('All',sum(outcomes.values()),'equal-size nonempty supports at periods 3 to 5',dict(outcomes))


def windows(t,k):
    """Give all except one interval of offsets, using disjoint symbol blocks."""
    q = t*k
    assert k%2==t%2==1
    g = list(diagonal(q))
    for x in range(q):
        g[x*q*q+x*q] = 0
        for h,i in product(range(1,t),range(k)):
            y = (x+h*k+i-k//2)%q
            z = (x+2*h*k+(2*i)%k-k//2)%q
            g[x*q*q+y*q] = z+1
    return tuple(g)


def exercises():
    total = 0
    for q in range(5,24):
        for k in range(3,q-1,2):
            for seed in (87,163):
                h = k//2
                D = range(-h,h+1)
                g,_ = system(q,(D,D,D),seed)
                table,info = oc.discover(g)
                assert info['source']=='overlap' and mf.margins(table)==g
                assert info['representatives']==k
                total += 1
    print(total,'independently relabeled circular interval tables solved')
    g,_ = system(7,([3,1,2,0],[1,0,2,4],[5,6,0,4]),11)
    table,info = oc.discover(g)
    assert info['method']=='parity' and mf.margins(table)==g
    print('Irregular support, period 7, kernel free bits',info['dimension'])


def boards():
    saved = []
    cases = [(q,0) for q in range(4,13)]+[(15,0),(25,0),(9,3),(15,5),(21,7)]
    for i,(q,k) in enumerate(cases):
        n = q*q
        seed = 9137+i
        raw = windows(q//k,k) if k else diagonal(q)
        grid = scramble(raw,Random(seed),bool(i%2))
        assert bands.masks(grid,n,q)
        state,answers,info = bp.solve(grid)
        assert state=='sat' and info['rule']=='rotation'
        oriented = bands.transpose(grid,n) if info['transposed'] else grid
        g,_ = bp.compress(oriented,n,q,info['band'])
        assert mf.discover(g,rotations=False,profiles=False)[0]=='unknown'
        proof = json.loads(json.dumps(info['proof']))
        assert mf.margins(oc.replay(g,proof))==g
        for board in answers:
            valid(board,grid)
        if q in (5,6) or (q,k)==(15,5):
            saved.append(dict(side=n,width=k,seed=seed,flip=bool(i%2),proof=proof))
            for action in ('repeat','drop','rename','period'):
                broken = deepcopy(proof)
                if action=='repeat':
                    broken['representatives'].append(broken['representatives'][0])
                elif action=='drop':
                    broken['representatives'].pop()
                elif action=='rename':
                    broken['axes'][0][0] = broken['axes'][0][1]
                else:
                    broken['period'] += 2
                rejects(oc.replay,g,broken)
        if not k and q%2==0:
            chart = proof['axes']
            chart = [[tuple(v) for v in row] for row in chart]
            needs = oc.quotient(g,chart,q)
            assert needs and oc.line(needs,q) is None and oc.parity(needs,q) is None
        if q in (5,6,15,25):
            res = complete.solve(grid)
            assert res.method=='projection + rotation' and res.nodes==0
            assert tuple(answers)==res.solutions
        print('Sudoku',n,'width',k or q-1,'period',info['period'],
              'representatives',info['representatives'],'for',info['holes'],'placements',
              info['method'],'two grids checked')
    print('Three certificates serialized and 12 damaged certificates rejected')
    return saved


def twisted():
    """Five ordinary labels and one extra row, box and digit."""
    n,q = 5,6
    grid = list(diagonal(q))
    for i in range(n):
        grid[i*q*q+i*q] = q
        grid[i*q*q+n*q] = i+1
        grid[n*q*q+i*q] = (i+1)%n+1
    grid = tuple(grid)
    g,_ = bp.compress(grid,q*q,q,0)
    assert bp.solve(grid,profiles=False)[0]=='unknown'
    state,_,info = bp.solve(grid)
    assert state=='sat'
    assert oc.discover(g) is None
    # Enumerate all five-by-five reduced witnesses, independently of the solver.
    columns = [set(range(n))-{(j+1)%n} for j in range(n)]
    def enumerate_rows(i,partial):
        if i==n:
            yield partial
            return
        js = sorted(set(range(n))-{i})
        for p in permutations(js):
            if all(d in columns[j] for j,d in zip(js,p)):
                triples = {(i,j,d) for j,d in zip(js,p)}
                for _,j,d in triples:
                    columns[j].remove(d)
                yield from enumerate_rows(i+1,partial|triples)
                for _,j,d in triples:
                    columns[j].add(d)
    row_types = Counter()
    count = 0
    for t in enumerate_rows(0,set()):
        assert mf.margins(Counter(((0,i),(1,j),(2,d+1)) for i,j,d in t))==g
        assert all({tuple((x+s)%n for x in triple) for triple in t}!=t for s in range(1,n))
        patterns = {tuple(sorted(((y-x)%n,(z-x)%n) for i,y,z in t if i==x)) for x in range(n)}
        row_types[len(patterns)] += 1
        count += 1
    assert count==80 and min(row_types)==info['minimum']==4
    print('Witnesses by number of relative row patterns',dict(row_types))
    res = complete.solve(grid)
    assert res.status=='multiple'
    for a in res.solutions:
        valid(a,grid)
    print('Twisted 36 by 36,',count,'reduced witnesses, zero invariant, current solver',res.method)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    small()
    exercises()
    records = boards()
    path = Path(__file__).with_name('orbit_proofs.json')
    content = json.dumps(records,separators=(',',':'))+'\n'
    if '--write' in sys.argv:
        path.write_text(content)
    assert path.read_text()==content
    twisted()
