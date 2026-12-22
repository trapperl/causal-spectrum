"""Reproduce discovery, certificate replay, negative controls and strip witnesses."""
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

from . import balance,borrow,local_maps,tight
from .borrow_family import tower,options,puzzle
from .capacity import scramble
from .census import exchange
from .conditional import initial,close,solve
from .map_checks import covers
from .moment_checks import relabel
from .partners import filter_pairs
from .path_law_checks import compile_counts
from .sudoku import insert
from .sudoku_checks import EXAMPLES,valid
from .tight_family import encode


def shuffle(graph,k,seed):
    n,edges = graph
    rng = Random(seed)
    names = rng.sample(range(1,10*n*k+1),n*k)
    rows = [names[i:i+k] for i in range(0,n*k,k)]
    excluded = defaultdict(set)
    for i,j in edges:
        for x,y in zip(rows[i],rows[j]):
            excluded[x].add(y)
    pivot = rows[-1][0]
    rng.shuffle(rows)
    return *local_maps.network(rows,excluded),next(i for i,r in enumerate(rows) if pivot in r)


def brute_parity(rows,bad):
    # Independent oracle. Enumerate all pairs of Boolean functions.
    blocks = local_maps.blocks(rows,bad,2)
    pos = []
    piv = {}
    start = 1
    for i,(scope,ts) in enumerate(blocks):
        pos.append(start)
        insert(piv,1|(((1<<len(ts))-1)<<start))
        start += len(ts)
        for j in range(i):
            other = blocks[j][1]
            pairs = [(k,h) for k,u in enumerate(ts) for h,v in enumerate(other)
                     if all(b not in bad[a] for a in u for b in v)]
            for a,b in product(range(1<<len(ts)),range(1<<len(other))):
                if all((a>>k ^ b>>h)&1==0 for k,h in pairs):
                    insert(piv,(a<<pos[i])|(b<<pos[j]))
    return 0 in piv


def controls():
    assert borrow.solve((),{})[:2]==("sat",())
    assert borrow.solve(((),),{})[0]=="unsat"
    rng = Random(57617)
    counts = Counter()
    for t in range(220):
        k = 2 if t<100 else 3
        n = rng.randrange(3,6)
        rows = [tuple(range(1+i*k,1+(i+1)*k)) for i in range(n)]
        adj = defaultdict(set)
        threshold = rng.random()*.65
        for r,s in combinations(rows,2):
            for a,b in product(r,s):
                if rng.random()<threshold:
                    adj[a].add(b)
        rows,bad = local_maps.network(rows,adj)
        answers = {w for w in product(*rows) if borrow.valid(rows,bad,w)}
        proof = local_maps.discover(rows,bad)
        if proof:
            assert not answers and local_maps.check(rows,bad,proof)
        if t<100:
            assert bool(proof)==brute_parity(rows,bad)
        status,choice,certificate = borrow.solve(rows,bad)
        counts[status] += 1
        assert status!='sat' or choice in answers
        assert status!='unsat' or not answers
    print('220 exhaustive small networks',dict(counts),'100 compared with all Boolean truth tables')


def branches():
    rows,bad,pivot = shuffle(tower(5,1),3,2289)
    for row in rows:
        for x in row:
            small = local_maps.pinned(rows,bad,x)
            bits,groups,al = borrow.packed(small,bad)
            live,al = filter_pairs(sum(groups.values()),list(groups.values()),al)
            assert live and local_maps.discover(small,bad,1) is None
    assert not local_maps.discover(rows,bad,2)
    result,_,proof = borrow.solve(rows,bad,reduce=False)
    assert result=='unsat' and proof['end']['pivot']==pivot
    print('11 rows, all 33 pins survived ordinary pair support and one-input parity')
    print('two-input parity refuted all pivot cases, links',
          [len(p['links']) for p in proof['end']['cases']])
    # Adding a restriction between two discarded rows obstructs the
    # independent restoration rule. The parity test still works.
    n,edges = tower(7,1)
    graph = n,edges+[(7,8)]
    rows,bad,_ = shuffle(graph,3,172)
    status,_,proof = borrow.solve(rows,bad)
    assert status=='unsat' and not proof['steps']
    raw,truth = encode(options(graph,3))
    eqs,_ = relabel(raw,Random(126),len(truth))
    assert not tight.deductions(eqs)[0]
    fixed,_,_ = borrow.deductions(eqs)
    assert len(fixed)==len(truth)
    print('extra conflict, no two-way step, parity fallback fixed',len(fixed),'Boolean values')
    rows,bad,_ = shuffle(tower(5,2),4,119)
    # Transitivity of global color renaming lets us test one label per pivot.
    for row in rows:
        assert not local_maps.discover(local_maps.pinned(rows,bad,row[0]),bad)
    print('23 rows, one label at all 23 pivots, no one-stage width-two parity contradiction')

    # Petersen graph as disjoint pairs. Coloring by the smaller element
    # gives an explicit four-color witness. This pass should still stall.
    labels = list(combinations(range(5),2))
    edges = [(i,j) for i,j in combinations(range(10),2)
             if set(labels[i]).isdisjoint(labels[j])]
    assert all(labels[i][0]!=labels[j][0] for i,j in edges)
    rows,bad,_ = shuffle((10,edges),4,848)
    assert borrow.solve(rows,bad)[0]=='unknown'
    raw,truth = encode(options((10,edges),4))
    eqs,_ = relabel(raw,Random(332),len(truth))
    assert not borrow.deductions(eqs)[0]
    print('10-row feasible Petersen control, no reduction or forced values')


def repeated():
    for q in (5,6):
        for levels in range(1,5):
            graph = tower(q,levels)
            rows,bad,_ = shuffle(graph,levels+2,9931+levels)
            status,choice,proof = borrow.solve(rows,bad,parity=False)
            assert status==('unsat' if q%2 else 'sat') and len(proof['steps'])==levels
            if choice:
                assert borrow.valid(rows,bad,choice)
            print('network',len(rows),'rows',levels+2,'options, steps',levels,'active',status)
            if levels>3:
                continue
            eqs,truth = encode(options(graph,levels+2))
            signed,names = relabel(eqs,Random(q+levels),len(truth))
            assert not tight.deductions(signed)[0]
            fixed,joined,proofs = borrow.signed(signed,witness=q==6,parity=False)
            assert len(proofs)==1 and len(fixed)==len(truth)
            assert all(sum(fixed[abs(x)]==(x>0) for x in g)==1 for g in signed)
            assert (fixed=={abs(x):int(t==(x>0)) for x,t in zip(names,truth)})==(q==5)
            print('  shuffled signed groups, old 0, verified values',len(fixed))
            if levels==1:
                factors,domains = compile_counts(eqs)
                assert exchange(factors,domains,tight=True)==domains
                new = exchange(factors,domains,borrow=True)
                if q==5:
                    assert all(new[i]=={7*int(v)} for i,v in enumerate(truth))
                else:
                    assert new==domains
                print('  forced count ports',sum(len(new[i])==1 for i in range(len(truth))))


def strips(write):
    path = Path(__file__).with_name('borrow_proofs.json')
    records = {} if write else json.loads(path.read_text())
    for q in (5,6):
        for levels in (1,2):
            b = puzzle(q,levels)
            args,truth = scramble(b,832+q+levels)
            del b
            def test(equations):
                assert not tight.deductions(equations)[0]
                if q==5 and levels==1:
                    fixed,joined,proof = borrow.signed(equations,reduce=False)
                    assert fixed and len(proof)==1
                    if write:
                        records['parity'] = json.loads(json.dumps(proof[0]))
                    guard,record = records['parity']
                    assert borrow.replay_guard(tuple(joined.values()),guard,record)[0]=='unsat'
                    bad = deepcopy(record)
                    bad['end']['cases'][0]['links'] = []
                    rejected(joined,guard,bad)
                if q==5:
                    return borrow.deductions(equations)
                assert not borrow.deductions(equations)[0]
                return borrow.construct(equations)
            answer,joined,proofs = balance.strip(*args,deduce=test)
            assert len(proofs)==1 and len(proofs[0][1]['steps'])==levels
            key = str(q)+'-'+str(levels)
            if write:
                records[key] = json.loads(json.dumps(proofs[0]))
            guard,record = records[key]
            status,_ = borrow.replay_guard(tuple(joined.values()),guard,record)
            assert status==('unsat' if q==5 else 'sat')
            for field in ('swaps','down','up'):
                bad = deepcopy(record)
                bad['steps'][0][field] = []
                rejected(joined,guard,bad)
            holes,rows,cols = args
            assert answer.keys()==holes and (answer==truth)==(q==5)
            seen_rows,seen_cols = defaultdict(set),defaultdict(set)
            for (r,c),t in answer.items():
                assert t not in seen_rows[r] and t not in seen_cols[c]
                seen_rows[r].add(t)
                seen_cols[c].add(t)
            assert seen_rows==rows and seen_cols==cols
            print('strip',key,'verified digits',len(answer),'of',len(truth),
                  'different from construction',sum(t!=truth[p] for p,t in answer.items()))
    if write:
        path.write_text(json.dumps(records,separators=(',',':'))+'\n')
    print('replayed five certificates, rejected thirteen corruptions')


def rejected(joined,guard,record):
    try:
        borrow.replay_guard(tuple(joined.values()),guard,record)
    except ValueError:
        return
    raise AssertionError('corruption not rejected')


def grids():
    rng = Random(441193)
    live,units,al,cells,board = initial([0]*16)
    truth = [board(s) for s in covers(live,units,al)]
    for i in range(400):
        grid = [x if rng.random()<.3 else 0 for x in rng.choice(truth)]
        if i%2:
            grid[rng.randrange(16)] = rng.randint(1,4)
        expected = {t for t in truth if all(x in (0,y) for x,y in zip(grid,t))}
        live,units,al,cells,board = initial(grid)
        live,al,_ = balance.reduce_events(live,units,al,deduce=borrow.deductions)
        assert {board(s) for s in covers(live,units,al)}==expected
        result = solve(grid,borrow=True)
        if result['status']=='sat':
            assert result['grid'] in expected
        if result['status']=='unsat':
            assert not expected
    print('400 small grids, every solution set preserved')
    lines = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    old = new = removed = 0
    for s in list(EXAMPLES)+[line.split()[-2] for line in lines]:
        grid = list(map(int,s))
        live,units,al,cells,board = initial(grid)
        live,al = close(live,units,al)
        old += live.bit_count()==81
        after,_,_ = balance.reduce_events(live,units,al,deduce=borrow.deductions)
        assert after
        removed += live.bit_count()-after.bit_count()
        if after.bit_count()==81:
            valid(board(after),grid)
            new += 1
    print('57 archived grids, pair-only solved',old,'after fallback',new,'extra removals',removed)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    controls()
    branches()
    repeated()
    strips('--write' in sys.argv)
    grids()
