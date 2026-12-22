"""Fixed transfer cases generated after the map solver freeze."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import sys

from . import adaptive, map_search
from .alphabet_checks import feasible
from .alphabets import event_pass,valid
from .encodings_xor import sudoku
from .invent_boards import tables,read,valid as grid_valid
from .transforms import transform


def stream(family,parameter,index):
    root = Path(__file__).parent
    for line in (root/'map.sha256').read_text().splitlines():
        code,path = line.split()
        if sha256((root/Path(path).name).read_bytes()).hexdigest()!=code:
            raise RuntimeError('freeze mismatch')
    seed = sha256((root/'map_search.py').read_bytes()).hexdigest()
    return Random(f'{seed}/{family}/{parameter}/{index}')


def compare(sizes,data,truth,grid=None,ids=None):
    def check(status,x):
        if status!='unknown':
            assert status==('sat' if truth else 'unsat')
        if status=='sat':
            assert valid(sizes,data,x)
            if grid is not None:
                grid_valid(read(9,sum(bit for bit,i in ids.items() if x[i])),grid)
        return status
    def unpack(triple):
        status,x,stats = triple
        return check(status,x)
    results = {}
    results['events'] = unpack(event_pass(sizes,data))
    raw = map_search.solve(sizes,data)
    results['maps'] = unpack(raw)
    if grid is not None:
        results['strict'] = unpack(map_search.solve(sizes,data,strict=True))
        p = sudoku(grid)
        r = transform(p.rows,p.target)
        assert r.status!='unsat'
        if r.status=='sat':
            grid_valid(p.decode(r),grid)
        results['earlier'] = r.status
    # The extension starts anew on the same unmodified tables. Reuse its
    # independently measured pass instead of running the prefix twice.
    before = adaptive.solve(sizes,data,trials=64,maps=False)
    results['previous'] = check(before['status'],before['answer'])
    results['extended'] = results['maps'] if results['previous']=='unknown' else results['previous']
    return results,raw[2]


def grid_case(k,index):
    rng = stream('grid',k,index)
    def order():
        return [3*i+j for i in rng.sample(range(3),3) for j in rng.sample(range(3),3)]
    rows,cols = order(),order()
    digits = rng.sample(range(1,10),9)
    removed = rng.sample(digits,k)
    solved = [digits[(3*r+r//3+c)%9] for r in rows for c in cols]
    grid = [0 if d in removed else d for d in solved]
    n,ids,data = tables(grid)
    assert n==9
    return grid,ids,data


def graphs(p,index):
    rng = stream('graph',p,index)
    edges = [ij for ij in combinations(range(7),2) if rng.randrange(100)<p]
    pi = [rng.sample(range(3),3) for _ in range(7)]
    rng.shuffle(edges)
    data = [((i,j),[(pi[i][a],pi[j][b]) for a in range(3) for b in range(3) if a!=b])
            for i,j in edges]
    return [3]*7,data


def panel(family,parameter,n):
    count = Counter()
    for i in range(n):
        if family=='grid':
            grid,ids,data = grid_case(parameter,i)
            sizes = [2]*len(ids)
            truth = True
            label = ''.join(map(str,grid))
        else:
            sizes,data = graphs(parameter,i)
            truth = bool(feasible(sizes,data))
            grid = None
            ids = None
            label = len(data)
        result,stats = compare(sizes,data,truth,grid,ids)
        print(family,parameter,i,label,'sat' if truth else 'unsat',result,stats,flush=True)
        count['sat_truth'] += int(truth)
        for key,value in result.items():
            count[key] += int(value!='unknown')
    print('TOTAL',family,parameter,n,dict(count),flush=True)


def cycles(perms):
    remaining = set(range(len(perms[0])))
    lengths = []
    while remaining:
        i = min(remaining)
        length = 0
        while i in remaining:
            remaining.remove(i)
            length += 1
            i = perms[2][perms[1][perms[0][i]]]
        lengths.append(length)
    return sorted(lengths)


def links(n,index):
    rng = stream('links',n,index)
    complement = [rng.randrange(2) for _ in range(3)]
    def random_maps():
        return [rng.sample(range(n),n) for _ in range(3)]
    def graph(match):
        edges = {x:set() for x in range(3*n)}
        for i,p in enumerate(match):
            for x in range(n):
                for y in range(n):
                    if (y==p[x])!=complement[i]:
                        a,b = i*n+x,((i+1)%3)*n+y
                        edges[a].add(b)
                        edges[b].add(a)
        return edges
    first = random_maps()
    if index%2:
        second = random_maps()
    else:
        names = random_maps()
        second = [[names[(i+1)%3][p[names[i].index(x)]] for x in range(n)]
                  for i,p in enumerate(first)]
    return graph(first),graph(second),cycles(first)==cycles(second)


def test_links():
    counts = Counter()
    for i in range(20):
        left,right,truth = links(11,i)
        colors = {x:x//11 for x in left}
        counts['isomorphic'] += int(truth)
        result = {}
        for name,limit,exact in [('greedy',0,False),('pairs',400,False),('exact',400,True)]:
            stats = Counter()
            f = map_search.propose(left,right,colors,colors,stats,limit,exact)
            if f is not None:
                assert truth and len(set(f.values()))==len(left)
                assert all(colors[x]==colors[f[x]] and {f[z] for z in left[x]}==right[f[x]]
                           for x in left)
            if exact:
                assert (f is not None)==truth
            counts[name] += int(f is not None)
            result[name] = (f is not None,dict(stats))
        print('links',i,truth,result,flush=True)
    print('TOTAL links 20',dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    mode = sys.argv[1]
    if mode=='links':
        test_links()
    elif mode=='graph':
        for p in [40,65]:
            panel('graph',p,12)
    elif mode=='grid':
        for k in [3,4]:
            panel('grid',k,6)
    else:
        raise ValueError(mode)
