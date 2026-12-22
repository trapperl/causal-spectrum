"""Check discovery independently of the original graph layout and digit names."""
from collections import Counter
from itertools import permutations,product
from random import Random

from . import bands,band_projection as bp,complete,margin_folding as mf
from . import matching_projection as mp
from .matching_projection_checks import brute,graph
from .sudoku_checks import valid


def scramble(grid,rng,flip):
    """Every box can shuffle its slots independently inside the only active band."""
    n,b = bands.shape(grid)
    symbols = [0]+rng.sample(range(1,n+1),n)
    rows = rng.sample(range(b),b)
    stacks = rng.sample(range(b),b)
    result = [0]*(n*n)
    offset = rng.randrange(b)*n*b
    for i,j in product(range(b),repeat=2):
        for k,c in enumerate(rng.sample(range(b),b)):
            result[offset+i*n+j*b+k] = symbols[grid[rows[i]*n+stacks[j]*b+c]]
    return bands.transpose(result,n) if flip else tuple(result)


def graphs():
    rng = Random(901)
    counts = Counter()
    checked = 0
    for m in (1,2,3):
        for mask in range(1<<(m*m)):
            adj = graph(m,mask)
            original = mp.puzzle(adj)
            grid = scramble(original,rng,mask%2)
            res = complete.solve(grid)
            assert res.method.startswith('projection') and res.nodes==0
            assert res.status==('multiple' if brute(adj) else 'impossible')
            counts[res.method,res.status] += 1
            for answer in res.solutions:
                valid(answer,grid)
            # Check the section for every matching, including choices the
            # discovery implementation would not select itself.
            if m>1:
                g,_ = bp.compress(original,4*m*m,2*m,0)
                z = (2,1)
                data = mf.plan(g,z)
                assert data
                for perm in brute(adj):
                    table = mf.pivot_lift(g,z,data,perm)
                    assert mf.margins(table)==g
                    assert all(table[(0,i),(1,j),z]==1 for i,j in enumerate(perm))
                    checked += 1
    print('530 shuffled clue patterns, no search nodes',dict(counts))
    print('All',checked,'matching sections verified for graph sides two and three')
    for deficit in (0,1,2):
        adj = mp.augment([list(range(10-deficit)) for _ in range(10)])
        grid = scramble(mp.puzzle(adj),rng,deficit!=1)
        status,answers,info = bp.solve(grid)
        assert status==('sat' if deficit<2 else 'unsat')
        for a in answers:
            valid(a,grid)
        print('Side 484,',grid.count(0),'blanks, reduced by',info,'result',status)


def changed_symbols():
    rng = Random(607)
    counts = Counter()
    for trial in range(120):
        m = 3+trial%4
        adj = [[j for j in range(m) if rng.randrange(10)<trial%9+1] for _ in range(m)]
        grid = list(mp.puzzle(adj))
        # Replace the cyclic blocker formula by arbitrary locally consistent
        # labels. At most 2m-2 earlier labels can be unavailable at a position.
        cells = [(i,j) for i,j in product(range(m),repeat=2) if j not in adj[i]]
        rng.shuffle(cells)
        rows = [set() for _ in range(m)]
        boxes = [set() for _ in range(m)]
        for i,j in cells:
            d = rng.choice(sorted(set(range(2,2*m+1))-rows[i]-boxes[j]))
            grid[i*4*m*m+j*2*m] = d
            rows[i].add(d)
            boxes[j].add(d)
        puzzle = scramble(grid,rng,trial%2)
        status,answers,info = bp.solve(puzzle)
        assert status==('sat' if brute(adj) else 'unsat')
        counts[status] += 1
        for answer in answers:
            valid(answer,puzzle)
    print('120 recolored and shuffled examples, graph sides 3 through 6',dict(counts))


def check_order(g,table,reverse):
    h = {x:d.copy() for x,d in g.items()}
    steps = mf.fold(h,reverse)
    groups = {x:{x} for x in g}
    curr = table.copy()
    for x,y,_ in steps:
        groups[x].update(groups.pop(y))
        projected = Counter()
        for t,w in curr.items():
            projected[tuple(x if v==y else v for v in t)] += w
        curr = projected
    assert mf.margins(curr)==h
    lifted = mf.split(curr,steps)
    assert mf.margins(lifted)==g
    return {frozenset(part) for part in groups.values()}


def orders():
    rng = Random(1908)
    folded = 0
    for trial in range(250):
        # Blow up all three axes with unequal multiplicities.
        sizes = [rng.randint(1,3) for _ in range(3)]
        base = {t:rng.randrange(4) for t in product(*(range(n) for n in sizes))}
        labels = [[rng.randrange(n) for _ in range(rng.randint(3,5))] for n in sizes]
        scales = [[rng.randint(1,3) for x in row] for row in labels]
        table = Counter()
        for i,j,k in product(*(range(len(row)) for row in labels)):
            n = base[labels[0][i],labels[1][j],labels[2][k]]
            if n:
                table[(0,i),(1,j),(2,k)] = n*scales[0][i]*scales[1][j]*scales[2][k]
        g = mf.margins(table)
        a = check_order(g,table,False)
        assert a==check_order(g,table,True)
        folded += len(g)-len(a)
    print('250 integer tables, opposite orders give identical classes,',folded,'merges per order')


def exhaustive():
    # Independently enumerate attainable splits and all balanced demands.
    pairs = list(product(range(2),repeat=2))
    feasible = set()
    cases = 0
    for entries in product(range(3),repeat=4):
        totals = tuple(sum(entries[2*i:2*i+2]) for i in range(2))
        cols = tuple(sum(entries[j::2]) for j in range(2))
        for part in product(*(range(n+1) for n in entries)):
            feasible.add((entries,tuple(sum(part[2*i:2*i+2]) for i in range(2)),
                          tuple(sum(part[j::2]) for j in range(2))))
        for row in product(*(range(x+1) for x in totals)):
            for col in product(*(range(y+1) for y in cols)):
                if sum(row)!=sum(col):
                    continue
                g = {}
                for (i,j),n in zip(pairs,entries):
                    if n:
                        mf.edge(g,(0,i),(1,j),n)
                for axis,caps,first in ((0,totals,row),(1,cols,col)):
                    for i,(n,k) in enumerate(zip(caps,first)):
                        for j,w in enumerate((k,n-k)):
                            if w:
                                mf.edge(g,(axis,i),(2,j),w)
                status,table,info = mf.discover(g)
                assert status==('sat' if (entries,row,col) in feasible else 'unsat')
                cases += 1
    print('All',cases,'balanced 2 by 2 systems with capacities up to two,',len(feasible),'feasible')


def independent():
    # No matching layout or reference solution is used to draw the clues.
    for seed,b,count in [(273,3,1000),(8441,3,1000),(8442,4,200)]:
        rng = Random(seed)
        n = b*b
        counts = Counter()
        forced = 0
        for trial in range(count):
            grid = [0]*(n*n)
            for p in rng.sample(range(b*n),rng.randrange(1,b*n)):
                r,c = divmod(p,n)
                seen = set(grid[r*n:(r+1)*n])
                for i in range(b):
                    start = i*n+c//b*b
                    seen.update(grid[start:start+b])
                allowed = sorted(set(range(1,n+1))-seen)
                if allowed:
                    grid[p] = rng.choice(allowed)
            assert bands.masks(grid,n,b)
            status,answers,info = bp.solve(grid)
            ref,_ = complete.search_bands(tuple(grid),n,b,set(range(1,b)))
            assert status=='unknown' or (status=='sat')==bool(ref)
            for a in answers:
                valid(a,grid)
            counts[status] += 1
            forced += int(bool(info.get('forced')))
        print('Independent',n,'by',n,'seed',seed,dict(counts),'decisions using forced triples',forced)


def diagonal(q):
    return tuple((1+i if i==j else 0) if c==0 else c*q+1+(i+j)%q
                 for i,j,c in product(range(q),repeat=3))+(0,)*(q**4-q**3)


def limit():
    for q in (5,15,25):
        grid = diagonal(q)
        g,_ = bp.compress(grid,q*q,q,0)
        assert bp.solve(grid,rotations=False,profiles=False)[0]=='unknown'
        assert bp.solve(grid)[0]=='sat'
        # Index by Z_(q/5) x Z_5. Take coordinatewise midpoints.
        m = q//5
        table = Counter()
        for i,j in permutations(range(q),2):
            k = 5*((i//5+j//5)*((m+1)//2)%m)+(i%5+j%5)*3%5
            table[(0,i),(1,j),(2,k+1)] += 1
        assert mf.margins(table)==g
        # Change just the five-point subsystem. Merge rows zero and one.
        coarse = Counter()
        for (x,y,z),n in table.items():
            if x[1]>=5 or y[1]>=5:
                coarse[(0,0) if x==(0,1) else x,y,z] += n
        for i,row in enumerate(((1,3,None,4,0),(2,4,0,None,1),(3,2,1,0,None)),2):
            for j,k in enumerate(row):
                if k is not None:
                    coarse[(0,i),(1,j),(2,k+1)] += 1
        for j,ds in enumerate(((4,),(0,),(3,4),(1,2),(2,3))):
            for d in ds:
                coarse[(0,0),(1,j),(2,d+1)] += 1
        target = {}
        for x,nb in g.items():
            for y,n in nb.items():
                if x<y:
                    mf.edge(target,(0,0) if x==(0,1) else x,y,n)
        assert mf.margins(coarse)==target
        assert coarse[(0,0),(1,1),(2,1)]==1
        assert (2,1) not in g[0,0] and (1,1) not in g[0,1]
        print('Diagonal side',q*q,'feasible, old pass unknown, rotation succeeds, verified nonliftable merged table')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    exhaustive()
    orders()
    graphs()
    changed_symbols()
    independent()
    limit()
