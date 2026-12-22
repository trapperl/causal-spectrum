"""Shuffled set discovery, replay, exhaustive controls and compressed Sudoku tests."""
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import combinations,permutations
import json
from math import comb
from pathlib import Path
from random import Random
import sys

from . import balance,borrow,borrow_family,capacity,global_counts as gc
from . import palette_sets as ps,substitutions as sub,tight_family
from .borrow_checks import shuffle
from .phase_checks import rejects


def arc_graph(arcs):
    """Only the generator knows the directed endpoints."""
    arcs = sorted(set(arcs))
    out = defaultdict(list)
    for i,(x,y) in enumerate(arcs):
        out[x].append(i)
    edges = {tuple(sorted((i,j))) for i,(x,y) in enumerate(arcs) for j in out[y]}
    return len(arcs),sorted(edges)


def shift(n):
    return arc_graph(combinations(range(n),2))


def symmetric(n):
    return arc_graph(permutations(range(n),2))


def wrap(graph):
    return arc_graph(pair for i,j in graph[1] for pair in ((i,j),(j,i)))


def verified(graph,k,seed,expected):
    rows,bad,_ = shuffle(graph,k,seed)
    result = ps.discover(rows,bad)
    assert result
    status,answer = ps.replay(rows,bad,json.loads(json.dumps(result)))
    assert status==expected
    if answer:
        assert borrow.valid(rows,bad,answer)
    return rows,bad,result


def thresholds():
    records = {}
    for k in (3,4,5):
        for make,limit,rule in [(shift,2**k,'distinct'),
                                (symmetric,comb(k,k//2),'incomparable')]:
            for seed in (55,314,717):
                verified(make(limit),k,seed,'sat')
                rows,bad,record = verified(make(limit+1),k,seed,'unsat')
                level, = record['levels']
                assert level['rule']==rule and len(level['cuts'])==(limit-1 if make==shift else limit+1)
            print(make.__name__,k,'colors, constructed at',limit,'refuted at',limit+1,'three shuffles')
            if k==3:
                records[rule] = dict(seed=seed,proof=record)
                broken = deepcopy(record)
                broken['levels'][0]['cuts'].pop()
                rejects(ps.replay,rows,bad,broken)
                broken = deepcopy(record)
                broken['labels'][0][1].pop()
                rejects(ps.replay,rows,bad,broken)
                first,second = level['cuts'][0]
                a,b = [record['labels'][i][1][0] for i in (first[0],second[0])]
                corrupted = deepcopy(bad)
                corrupted[a].remove(b)
                corrupted[b].remove(a)
                rejects(ps.replay,rows,corrupted,record)
                if make==symmetric:
                    broken = deepcopy(record)
                    broken['levels'][0]['rule'] = 'distinct'
                    rejects(ps.replay,rows,bad,broken)
    return records


def nested():
    g = 4,list(combinations(range(4),2))
    for depth in range(1,4):
        g = wrap(g)
        rows,bad,proof = verified(g,3,91+depth,'unsat')
        sizes = [g[0]]+[len(level['cuts']) for level in proof['levels']]
        assert sizes==[540,60,12,4][3-depth:]
        broken = deepcopy(proof)
        broken['levels'] = broken['levels'][:-1]
        rejects(ps.replay,rows,bad,broken)
        print('Recovered layers',sizes)
    for n in (5,6):
        g = wrap(borrow_family.tower(n,1))
        for seed in (48,110):
            rows,bad,proof = verified(g,3,seed,'unsat' if n==5 else 'sat')
            if n==5:
                assert [x['rule'] for x in proof['levels']]==['reduce','maps']
                broken = deepcopy(proof)
                broken['levels'][-1]['proof']['steps'][0]['swaps'] = []
                rejects(ps.replay,rows,bad,broken)
                saved = dict(seed=seed,proof=proof)
        print('Set reduction to a cycle with copies,',g[0],'rows,',
              'refuted by the earlier maps' if n==5 else 'witness checked')
    return saved


def feasible(graph,k):
    """Independent exact backtracking, used only for small test controls."""
    n,edges = graph
    adj = [set() for _ in range(n)]
    for i,j in edges:
        adj[i].add(j)
        adj[j].add(i)
    assigned = {}
    def search():
        if len(assigned)==n:
            return True
        i = max((j for j in range(n) if j not in assigned),
                key=lambda j:(len(adj[j]&assigned.keys()),len(adj[j])))
        seen = {assigned[j] for j in adj[i] if j in assigned}
        for color in range(k):
            if color not in seen:
                assigned[i] = color
                if search():
                    return True
                del assigned[i]
        return False
    return search()


def controls():
    rng = Random(736)
    outcomes = Counter()
    for trial in range(500):
        if trial%2:
            n = rng.randint(4,6)
            arcs = list(permutations(range(n),2))
            graph = arc_graph(rng.sample(arcs,rng.randint(5,min(15,len(arcs)))))
        else:
            n = rng.randint(5,10)
            pairs = list(combinations(range(n),2))
            graph = n,rng.sample(pairs,rng.randint(4,len(pairs)))
        k = 3+int(trial%5==0)
        rows,bad,_ = shuffle(graph,k,trial)
        proof = ps.discover(rows,bad)
        status = 'unknown' if proof is None else ps.replay(rows,bad,proof)[0]
        yes = feasible(graph,k)
        assert status=='unknown' or (status=='sat')==yes
        outcomes[status] += 1
    print('500 small networks compared with an exact solver',dict(outcomes))


def strips():
    for make,n,active in [(shift,9,False),(shift,8,True),(symmetric,4,False),(symmetric,3,True)]:
        graph = make(n)
        data = borrow_family.options(graph,3)
        board = tight_family.puzzle(data)
        args,truth = capacity.scramble(board,673)
        del board
        def engine(equations):
            fixed,joined,proofs = gc.deductions(equations)
            if active:
                assert not fixed
                answer,links,records = sub.signed(equations,witness=True)
                assert 'palettes' in records[0][1]
                assert borrow.replay_guard(links.values(),*records[0])[0]=='sat'
                return answer,links,records
            proof = next(step for step in proofs if 'substitution' in step)
            assert 'palettes' in proof['substitution']
            assert gc.replay(tuple(joined.values()),[proof])[0].cap==0
            return fixed,joined,proofs
        answer,_,_ = balance.strip(*args,deduce=engine)
        holes,rows,cols = args
        assert answer.keys()==holes
        for (i,j),x in answer.items():
            rows[i].remove(x)
            cols[j].remove(x)
        assert not any(rows.values()) and not any(cols.values())
        changed = sum(answer[k]!=x for k,x in truth.items())
        assert bool(changed)==active
        print('Sudoku',make.__name__,n,'verified',len(answer),'digits, changed',changed)


def limit():
    for n in (4,5):
        graph = arc_graph(list(combinations(range(n),2))+[(i,0) for i in range(1,n)])
        assert feasible(graph,3)==(n==4)
        rows,bad,_ = shuffle(graph,3,99)
        res = ps.discover(rows,bad)
        expected = 'sat' if n==4 else 'unsat'
        assert res and ps.replay(rows,bad,res)[0]==sub.run(rows,bad)[0]==expected
        print('Mixed directions',n,'indices,',graph[0],'rows,',
              'feasible' if n==4 else 'impossible', 'relation pass',expected)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    saved = thresholds()
    saved['maps'] = nested()
    path = Path(__file__).with_name('palette_proof.json')
    content = json.dumps(saved,separators=(',',':'))+'\n'
    if '--write' in sys.argv:
        path.write_text(content)
    assert path.read_text()==content
    controls()
    strips()
    limit()
