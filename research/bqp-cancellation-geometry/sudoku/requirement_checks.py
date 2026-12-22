"""Reproduce the positive and negative results. No external libraries."""
from collections import Counter
from copy import deepcopy
from itertools import product, permutations, combinations
import json
from pathlib import Path
from random import Random
import sys

from . import bands, joint, odd_layers, operation_grid, rotation, requirements as learn
from . import requirement_grid as grid
from .joint_family import pairs
from .odd_checks import cart, cycle, graph, petersen, relabel
from .phase_checks import rejects
from .sudoku_checks import EXAMPLES, valid


def networks():
    g = graph(petersen())
    edges = cart(petersen(),petersen())[1]
    baseline = learn.synthesize(g,[0])
    fit = learn.synthesize(g)
    t = fit['table']
    assert baseline['score']==30 and fit['score']==34 and t==1545
    print('Petersen square, no marker 30, one marker 34, winning trace',
          len(fit['trace']),'conflicts, accepted slots',[i for i in range(12) if t>>i&1])
    rules = learn.requirements(g,t)
    def direct(g,t,mask,edges):
        n = len(g)
        ids = {n*x+y for x,y in learn.selection(g,t,mask)}
        if not any(i in ids and j in ids for i,j in edges):
            return len(ids)
    scores = []
    for m in range(1024):
        answer = learn.evaluate(rules,m)
        assert answer==direct(g,t,m,edges)
        scores.append(answer)
    assert Counter(scores)=={None:1012,10:2,34:10}
    print(len(rules[0]),'local equations, all 1024 masks checked, 12 safe, 10 optimal')
    rng = Random(781)
    for _ in range(40):
        data = 5,[e for e in combinations(range(5),2) if rng.randrange(2)]
        small,t2 = graph(data),rng.randrange(4096)
        rules = learn.requirements(small,t2)
        for m in range(32):
            assert learn.evaluate(rules,m)==direct(small,t2,m,cart(data,data)[1])
    print('40 other graph/table pairs, all 1280 marker inputs checked directly')
    for seed in range(10):
        h = relabel(cart(petersen(),petersen()),seed)
        parts = odd_layers.layers(h)
        chosen,cert = learn.discover(h,parts)
        assert len(chosen)==34 and learn.replay(h,cert)==chosen
        bound = odd_layers.refute(h,parts,35,joint.capacity)
        assert odd_layers.check(h,35,bound,joint.verified_bound)
    wrong = deepcopy(cert)
    wrong['table'] = 4095
    wrong['score'] = 100
    rejects(learn.replay,h,wrong)
    print('10 shuffled squares, 34 selected and 35 independently excluded')
    for p in (5,6,7,8,9,10,12):
        g = relabel(pairs(p),p)
        rules = learn.requirements(g,t)
        masks = joint.groups(g)
        score,m = max((learn.evaluate(rules,m) or 0,m) for m in masks)
        assert score==len(g)+2*(p-1)*(p-2)
        chosen = learn.selection(g,t,m)
        assert len(chosen)==score and all(u not in chosen or v not in chosen
                                          for u,v in learn.square(g))
        print('Frozen table, points',p,'proposals',len(masks),'selected',score)
    g = graph(cycle(9))
    rules = learn.requirements(g,t)
    assert max(learn.evaluate(rules,m) or 0 for m in range(512))==9
    assert learn.synthesize(g)['score']==24
    h = graph(cart(cycle(9),cycle(9)))
    chosen = rotation.witness(h,odd_layers.layers(h))
    assert len(chosen)==36 and all(not h[v]&chosen for v in chosen)
    print('9-cycle square, fixed table 9, refit 24, rotation optimum 36')
    return dict(seed=seed,selection=cert,upper=bound)


def colorings(adj,b):
    """Exhaust all partitions into at most b colors. No budget or pair filter."""
    v = [-1]*len(adj)
    def visit(k):
        def priority(i):
            return len({v[j] for j in adj[i] if v[j]>=0}),len(adj[i])
        x = max((i for i,c in enumerate(v) if c<0),key=priority,default=None)
        if x is None:
            yield tuple(v)
            return
        forbidden = {v[j] for j in adj[x]}
        for c in range(min(k+1,b)):
            if c not in forbidden:
                v[x] = c
                yield from visit(max(k,c+1))
                v[x] = -1
    yield from visit(0)


def exact(req,b):
    """After fixing U, each surviving OR becomes an edge for V."""
    count = 0
    if req is not None:
        for u in colorings(req.edges[0],b):
            count += 1
            adj = [s.copy() for s in req.edges[1]]
            for (x,y),(i,j) in req.either:
                if u[x]==u[y]:
                    adj[i].add(j)
                    adj[j].add(i)
            v = next(colorings(adj,b),None)
            if v is not None:
                assert req.accepts((u,v))
                return True,count
    return False,count


def tiny():
    # Independent oracle using every completed 4x4 grid and every digit recoding.
    layouts = list(grid.layouts(True))
    assert len(layouts)==31
    coords = list(product(range(2),repeat=4))
    def legal(bits,p):
        return len({(tuple(row[k] for k in p),x) for row,x in zip(coords,bits)})==2**len(p)
    perms = list(permutations(range(4)))
    def possible(board):
        sides = {p for layout in layouts for p in layout}
        projections = {pair:{p for p in sides if legal([int(d in pair) for d in board],p)}
                       for pair in combinations(range(1,5),2)}
        out = set()
        for labels in perms:
            a,c = [projections[tuple(i+1 for i,x in enumerate(labels) if x&bit)]
                   for bit in (1,2)]
            out.update((p,q) for p,q in layouts if p in a and q in c)
        return out
    boards = {}
    for rows in product(permutations(range(1,5)),repeat=4):
        board = sum(rows,())
        if bands.masks(board,4,2) is not None:
            boards[board] = possible(board)
    assert len(boards)==288
    rng = Random(232)
    cases = list(boards)
    for _ in range(60):
        p = [d if rng.randrange(3)==0 else 0 for d in rng.choice(cases[:288])]
        if rng.randrange(2):
            p[rng.randrange(16)] = rng.randrange(1,5)
        cases.append(tuple(p))
    for puzzle in cases:
        want = set().union(*(allowed for board,allowed in boards.items()
                             if all(not d or d==x for d,x in zip(puzzle,board))))
        got = {l for l in layouts if exact(grid.derive(puzzle,l),2)[0]}
        assert want==got
    print(len(cases)*len(layouts),'layout checks vs 288 complete grids and 24 digit recodings')


def archive():
    lines = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    cases = list(EXAMPLES)+[line.split()[-2] for line in lines]
    survivors = []
    early = 0
    for j,s in enumerate(cases):
        puzzle = list(map(int,s))
        assert grid.solve(puzzle) is None
        if not any(grid.derive(puzzle,l) for l in grid.layouts()):
            early += 1
        for p in combinations(range(4),3):
            req = grid.derive(puzzle,(p,tuple(range(4))))
            if req is not None:
                hit,count = exact(req,3)
                assert not hit
                survivors.append((j+1,next(i for i in range(4) if i not in p),count))
    assert (len(cases),early,len(survivors),sum(x[2] for x in survivors))==(57,54,15,770)
    print('Archived grids, 0 of 57 solved, 54 immediately exclude all 21 compact layouts')
    print('228 one-coordinate omissions, 213 immediate contradictions, 15 exhausted')
    print('Nonempty first colorings (case, omitted index, count)',[x for x in survivors if x[2]])
    return survivors


def generated(b,seed):
    rng = Random(seed)
    def latin():
        adj = [set(range(b)) for _ in range(b)]
        out = []
        for _ in range(b):
            row = bands.matching([rng.sample(sorted(x),len(x)) for x in adj])
            out.append(row)
            for x,v in zip(adj,row):
                x.remove(v)
        return out
    u,v = [[latin() for _ in range(b)] for _ in range(2)]
    digits = rng.sample(range(1,b*b+1),b*b)
    puzzle,truth = [],[]
    for a,i,s,j in product(range(b),repeat=4):
        x,y = u[a][i][s],v[s][a][j]
        symbol = digits[b*x+y]
        truth.append(symbol)
        puzzle.append(symbol if (a==s==0 or x==y) else 0)
    return puzzle,tuple(truth)


def grids():
    for b in (2,3,4,5,6,8):
        puzzle,truth = generated(b,290)
        ans,proof = grid.solve(puzzle)
        assert ans==truth and grid.check(puzzle,proof)==ans
        valid(ans,puzzle)
        assert operation_grid.solve(puzzle) is None
        clues = sum(bool(x) for x in puzzle)
        assert clues==b**3+b*b-b
        print('Side',b*b,'clues',clues,'recovered',len(ans)-clues,'layout',proof['layout'])
        if b==3:
            rows = [r for r in grid.describe(puzzle)['layouts'] if 'classes' in r]
            row, = rows
            assert row['layout']==proof['layout'] and not row['either']
            assert all(set(ids)=={0,1,2} for ids in row['classes'])
            assert row['different']==[list(combinations(range(3),2))]*2
            print('9x9 before search, 1 layout left, two triples of distinct labels')
        if b==4:
            saved = dict(grid=puzzle,proof=proof)
            bad = deepcopy(proof)
            bad['tables'][0] = [0]*len(proof['tables'][0])
            rejects(grid.check,puzzle,bad)
    rng = Random(373)
    for b in (3,4):
        for fraction in (.15,.3,.5):
            hits = [0,0]
            for seed in range(20):
                _,truth = generated(b,530+seed)
                puzzle = [x if rng.random()<fraction else 0 for x in truth]
                for j,solver in enumerate((operation_grid.solve,grid.solve)):
                    hit = solver(puzzle)
                    if hit:
                        valid(hit[0],puzzle)
                        hits[j] += 1
            print('Side',b*b,'random clue probability',fraction,'old/new out of 20',*hits)
    return saved


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    tiny()
    records = dict(network=networks(),archive=archive(),sudoku=grids())
    path = Path(__file__).with_name('requirement_proofs.json')
    if '--write' in sys.argv:
        path.write_text(json.dumps(records,separators=(',',':'))+'\n')
    saved = json.loads(path.read_text())
    assert saved==json.loads(json.dumps(records))
    record = saved['network']
    h = relabel(cart(petersen(),petersen()),record['seed'])
    assert len(learn.replay(h,record['selection']))==34
    assert odd_layers.check(h,35,record['upper'],joint.verified_bound)
    record = saved['sudoku']
    valid(grid.check(record['grid'],record['proof']),record['grid'])
    print('Stored examples replayed and corrupted tables rejected')
