"""Reproduce operation discovery and check all outputs independently."""
from collections import Counter
from copy import deepcopy
from itertools import product,combinations
import json
from pathlib import Path
from random import Random
import sys

from . import bands,joint,odd_layers,operations as op,operation_grid,phases,rotation
from .joint_checks import graph
from .joint_family import clebsch,disjoint
from .odd_checks import cart,cycle,relabel
from .phase_checks import rejects
from .phase_family import petersen
from .sudoku_checks import EXAMPLES,valid


def independent(g,t):
    """Read the operation as a vertex map and test every edge of the square."""
    n = len(g)
    images = sum(map(list,t),[])
    edges = [(i,j) for i,nb in enumerate(g) for j in nb if i<j]
    return all(images[a] in g[images[b]] for a,b in cart((n,edges),(n,edges))[1])


def small():
    count = 0
    for n in (2,3):
        edges = list(combinations(range(n),2))
        for s in range(1<<len(edges)):
            g = graph((n,[p for j,p in enumerate(edges) if s>>j&1]))
            count += 1
            for raw in product(range(n),repeat=n*n):
                t = [raw[i:i+n] for i in range(0,len(raw),n)]
                assert op.verifies(g,t)==independent(g,t)
            status,t,visits = op.blank(g)
            assert status=='found' and independent(g,t)
    print(count,'small graphs, exhaustive verification of every possible binary table')
    rng = Random(3577)
    for _ in range(150):
        n = rng.randrange(3,10)
        g = graph((n,[e for e in combinations(range(n),2) if rng.random()<.46]))
        best = max(x.bit_count() for x in range(1<<n) if all(
            not (x>>i&1 and x>>j&1) for i in range(n) for j in g[i]))
        b = op.matching_bound(g)
        assert b is None or b>=best
        method,t = op.synthesize(g,24)
        if t is not None:
            assert independent(g,t)
    print('150 random graphs, all matching bounds and returned tables checked')
    g = relabel(petersen(),42)
    assert op.blank(g,1)[0]=='unknown'
    status,t,nodes = op.blank(g,1024)
    assert status=='impossible'
    print('Petersen, one node inconclusive, exhausted search after',nodes,'nodes, no table')


def normalize(t,names):
    inv = {x:i for i,x in enumerate(names)}
    return [[inv[t[i][j]] for j in names] for i in names]


def decoded(t):
    result = op.decode(t)
    assert result
    m,coords = result
    assert len(set(coords))==len(t)
    for i,j in product(range(len(t)),repeat=2):
        assert tuple((x+y)%q for x,y,q in zip(coords[i],coords[j],m))==coords[t[i][j]]
    return m,coords


def different():
    base = graph(clebsch())
    laws = []
    for seed,expected in [(0,[4,4]),(14,[4,2,2])]:
        names = Random(seed).sample(range(16),16)
        h = relabel(clebsch(),seed)
        status,t,cost = op.blank(h)
        assert status=='found'
        # Both tables are put back on exactly the same graph before comparison.
        t = normalize(t,names)
        assert independent(base,t)
        props = op.properties(t)
        assert props['commutative'] and props['associative'] and props['latin']
        moduli,coords = decoded(t)
        assert moduli==expected
        out = {16*i+j for i,j in product(range(16),repeat=2) if t[i][j] in base[0]}
        h2 = graph(cart(clebsch(),clebsch()))
        assert len(out)==80 and all(not h2[v]&out for v in out)
        assert joint.capacity(base)[0]==5
        print('Clebsch, blank table,',cost,'nodes, moduli',moduli,
              'nonidentity elements of order two',props['orders'].count(2),'lifted to',len(out))
        laws.append(dict(table=t,moduli=moduli,coords=coords))
    complete = graph((6,list(combinations(range(6),2))))
    kind,t = op.synthesize(complete)
    p = op.properties(t)
    assert independent(complete,t) and p['latin'] and p['identity']==0
    assert not p['commutative'] and not p['associative'] and op.decode(t) is None
    print('Six mutually conflicting labels, learned a noncommutative nonassociative Latin table')
    path = graph((5,[(i,i+1) for i in range(4)]))
    status,other,_ = op.blank(path)
    assert independent(path,other) and not op.properties(other)['latin']
    print('Five-vertex path, learned a nonbijective operation with image',op.properties(other)['image'])
    return dict(clebsch=laws,complete=t,path=other)


def gap(k):
    n = 3*k-1
    return n,[(x,y) for x,y in combinations(range(n),2) if k<=y-x<2*k]


def products():
    h = relabel(cart(cycle(17),cycle(17)),1729)
    out,cert = op.discover(h,odd_layers.layers(h))
    assert len(out)==136 and decoded(cert['table'])[0]==[17]
    assert op.replay(h,cert)==out
    print('Original scrambled square, 136 selected with no call to the clock solver')
    for k in (4,5,6):
        factor = gap(k)
        n,edges = cart(factor,factor)
        Random(k).shuffle(edges)
        g = graph(disjoint(edges))
        bags = joint.groups(g)
        h = joint.missing(len(g),bags)
        parts = odd_layers.layers(h)
        a = k*(3*k-1)
        assert len(bags)==n and len(parts)==2*(3*k-1)
        assert not joint.cover(g,n-a,bags)
        assert rotation.discover(h) is None
        for trial in (odd_layers.tree(h,parts),odd_layers.fold(h,parts),
                      odd_layers.assemble(h,parts,joint.capacity)):
            assert len(trial or [])<a
        out,cert = op.discover(h,parts)
        assert len(out)==a and op.replay(h,cert)==out
        assert op.matching_bound(graph(factor))==k
        bound = joint.layer_matching(h,parts,a+1)
        assert joint.checked(g,n-a-1,bound) and not joint.checked(g,n-a,bound)
        auto = joint.discover(g,n-a-1,bags)
        assert joint.checked(g,n-a-1,auto)
        template = joint.layer_cover(g,n-a,bags)
        phases.verify(g,n-a,template)
        assert len(set(template))==n-a
        broken = deepcopy(cert)
        broken['coords'][1] = broken['coords'][0]
        rejects(op.replay,h,broken)
        broken = deepcopy(cert)
        broken['table'] = [[0]*factor[0] for _ in range(factor[0])]
        rejects(op.replay,h,broken)
        broken = deepcopy(cert)
        broken['keep'] = list(range(factor[0]))
        rejects(op.replay,h,broken)
        print(len(g),'conflict rows,',n,'groups, optimal omissions',a,
              'refuted',n-a-1,'constructed',n-a,'labels')
        if k==4:
            example = dict(edges=[[i,j] for i,nb in enumerate(h) for j in sorted(nb) if i<j],
                           operation=cert,bound=bound)
    for k in (2,3,4,5,6,7,8,9,10):
        for seed in range(3):
            g = relabel(gap(k),seed)
            method,t = op.synthesize(g)
            assert method=='maps' and independent(g,t)
            assert op.matching_bound(g)==k
    h = relabel(cart(gap(3),cart(gap(3),gap(3))),5512)
    out,cert = op.discover(h,odd_layers.layers(h))
    assert len(out)==192 and op.replay(h,cert)==out
    print('27 shuffled factors, plus a three-dimensional case, 192 of 512')
    return example


def generated(b,seed):
    """Generate each Latin table independently by random perfect matchings."""
    rng = Random(seed)
    def latin():
        adj = [set(range(b)) for _ in range(b)]
        out = []
        for i in range(b):
            row = bands.matching([rng.sample(sorted(x),len(x)) for x in adj])
            out.append(row)
            for x,v in zip(adj,row):
                x.remove(v)
        return out
    u,v = latin(),latin()
    digits = rng.sample(range(1,b*b+1),b*b)
    puzzle,truth = [],[]
    for a,i,s,j in product(range(b),repeat=4):
        symbol = digits[u[i][s]*b+v[a][j]]
        truth.append(symbol)
        puzzle.append(symbol if (a==s==0 or (a==s and u[i][s]==v[a][j])) else 0)
    return puzzle,tuple(truth)


def grids():
    for b in (2,3,4,5,6,7,9,16):
        grid,truth = generated(b,594)
        ans,cert = operation_grid.solve(grid)
        valid(ans,grid)
        assert ans==truth and operation_grid.check(grid,cert)==ans
        clues = sum(bool(x) for x in grid)
        assert clues==2*b*b-b
        print('Sudoku side',b*b,'clues',clues,'verified blanks',len(ans)-clues)
        if b==6:
            example = dict(grid=grid,proof=cert)
            wrong = deepcopy(cert)
            wrong['first'][0][0] = wrong['first'][0][1]
            rejects(operation_grid.check,grid,wrong)
    rng = Random(174)
    for b in (3,6):
        _,truth = generated(b,941)
        hits = []
        for fraction in (.15,.3,.5):
            count = 0
            for _ in range(40):
                grid = [x if rng.random()<fraction else 0 for x in truth]
                hit = operation_grid.solve(grid)
                if hit:
                    valid(hit[0],grid)
                    count += 1
            hits.append(count)
        print('Same structured family, side',b*b,'random 15/30/50 percent clues, hits per 40',hits)
    lines = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    cases = list(EXAMPLES)+[line.split()[-2] for line in lines]
    hits = 0
    for line in cases:
        grid = list(map(int,line))
        hit = operation_grid.solve(grid)
        if hit:
            valid(hit[0],grid)
            hits += 1
    print(len(cases),'archived 9x9 puzzles, standalone table completions',hits)
    return example


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    small()
    data = dict(tables=different(),network=products(),sudoku=grids())
    path = Path(__file__).with_name('operation_proofs.json')
    if '--write' in sys.argv:
        path.write_text(json.dumps(data,separators=(',',':'))+'\n')
    page = path.with_name('Operations.html')
    prefix,rest = page.read_text().split('id="tables">',1)
    embedded,suffix = rest.split('</script>',1)
    payload = dict(laws=data['tables']['clebsch'],edges=clebsch()[1])
    if '--write' in sys.argv:
        embedded = json.dumps(payload,separators=(',',':'))
        page.write_text(prefix+'id="tables">'+embedded+'</script>'+suffix)
    assert json.loads(embedded)==json.loads(json.dumps(payload))
    saved = json.loads(path.read_text())
    assert saved==json.loads(json.dumps(data))
    case = saved['network']
    h = graph((121,case['edges']))
    assert len(op.replay(h,case['operation']))==44
    assert odd_layers.check(h,45,case['bound'],joint.verified_bound)
    case = saved['sudoku']
    valid(operation_grid.check(case['grid'],case['proof']),case['grid'])
    print('Saved records replayed, damaged coordinates, operations, sets and Sudoku table rejected')
