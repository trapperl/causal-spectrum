"""Independent truth, transfer of covers, and a checkable symmetry obstruction."""
from collections import Counter
from itertools import combinations,permutations,product
from random import Random
from .adaptive import solve as adaptive
from .alphabet_checks import feasible
from .alphabets import valid
from .map_search import (graph,refine,classes,force,propose,solve,verify,bitlist,
                         matching_links)
from .map_witness import construct
from .map_transfer import grid_case,grid_valid,read


def graphs():
    n = 5
    pairs = list(combinations(range(n),2))
    counts = Counter()
    for mask in range(1<<len(pairs)):
        adj = {i:set() for i in range(n)}
        for k,(i,j) in enumerate(pairs):
            if mask>>k & 1:
                adj[i].add(j)
                adj[j].add(i)
        possible = set()
        for p in permutations(range(n)):
            if all((j in adj[i])==(p[j] in adj[p[i]]) for i,j in pairs):
                possible.update(enumerate(p))
        colors = dict.fromkeys(adj,1)
        base,_ = refine(adj,adj,colors,colors)
        for a,b in pairs:
            truth = (a,b) in possible
            counts['queries'] += 1
            if base[a]!=base[b]:
                assert not truth
                continue
            left,right = force(base,base,a,b)
            refined = refine(adj,adj,left,right)
            if not refined:
                assert not truth
                continue
            exact = matching_links(adj,classes(refined[0])) is not None
            counts['links'] += int(exact)
            f = propose(adj,adj,left,right,Counter(),96)
            if f is not None:
                assert truth and f[a]==b and set(f.values())==set(adj)
                assert all({f[z] for z in adj[i]}==adj[f[i]] for i in adj)
            if exact:
                assert (f is not None)==truth
            counts['missed'] += int(truth and f is None)
    print('all 1024 five-vertex graphs',dict(counts))


def covers(live,units,al):
    """Exponential independent checker. No deductions beyond the supplied state."""
    todo = [(live,0)]
    while todo:
        mask,chosen = todo.pop()
        group = min((g & mask for g in units if not g & chosen),
                    key=int.bit_count,default=None)
        if group is None:
            assert all((g & chosen).bit_count()==1 for g in units)
            yield chosen
        else:
            for x in bitlist(group):
                todo.append((mask & al[x],chosen | x))


def small():
    rng = Random(642519)
    counts = Counter()
    def audit(live,units,al,certs):
        solutions = set(covers(live,units,al))
        dropped = sum(a for a,b,f in certs)
        counts['batches'] += 1
        for a,b,f in certs:
            assert verify(live,units,al,f,a,b)
            assert not verify(live,units,al,{**f,a:a},a,b)
            for chosen in solutions:
                moved = sum(f[x] for x in bitlist(chosen))
                assert moved in solutions
                if chosen & a:
                    assert not moved & dropped
                    counts['images'] += 1
        assert bool(solutions)==any(not (x & dropped) for x in solutions)
    for i in range(1000):
        n = rng.randrange(6)
        sizes = [rng.randint(1,3) for _ in range(n)]
        data = []
        for _ in range(rng.randrange(6)):
            scope = rng.sample(range(n),rng.randint(0,min(n,3)))
            rows = list(product(*(range(sizes[j]) for j in scope)))
            data.append((scope,rng.sample(rows,rng.randint(int(i%7!=0),min(6,len(rows))))))
        truth = feasible(sizes,data)
        status,x,_ = solve(sizes,data,audit=audit)
        counts[status] += 1
        for verdict,answer,_ in [(status,x,None)]+[construct(sizes,data,maps=m,bundles=b)
                                              for m,b in [(0,0),(1,0),(1,1)]]:
            if verdict=='sat':
                assert answer in truth
            if verdict=='unsat':
                assert not truth
    print('1000 enumerated networks',dict(counts))


def obstruction():
    for k in [3,4]:
        for i in range(6):
            grid,ids,data = grid_case(k,i)
            sizes = [2]*len(ids)
            def audit(live,units,al,decode):
                edges,c = graph(live,units,al)
                base,_ = refine(edges,edges,c,c)
                assert all(len({base[x] for x in bitlist(g & live)})==(g & live).bit_count()
                           for g in units)
                collisions = sum(base[x]==base[y] for x in edges for y in edges[x])//2
                grids = set()
                for chosen in covers(live,units,al):
                    x = decode(chosen)
                    assert valid(sizes,data,x)
                    board = read(9,sum(b for b,j in ids.items() if x[j]))
                    grid_valid(board,grid)
                    assert board not in grids
                    grids.add(board)
                assert grids
                print('stall',k,i,'events',len(edges),'classes',len(set(base.values())),
                      'same-group candidates 0','same-color conflicts',collisions,'completions',len(grids),flush=True)
            status,x,_ = construct(sizes,data,maps=True,audit=audit)
            assert status=='sat'


def triangle():
    data = [(p,[(i,j) for i in range(3) for j in range(3) if i!=j])
            for p in combinations(range(3),2)]
    old = adaptive([3]*3,data,trials=64,maps=False)
    new = adaptive([3]*3,data,trials=64)
    assert old['status']=='unknown' and new['status']=='sat' and new['stage']=='maps'
    print('triangle',old['status'],new['answer'],new['trace'][-1])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    triangle()
    graphs()
    small()
    obstruction()
