"""Independent tests of pattern recovery, matching projections and reconstruction."""
from collections import Counter
from copy import deepcopy
from itertools import product,permutations
import json
from pathlib import Path
from random import Random
import sys

from . import band_projection as bp,bands,complete,margin_folding as mf,profile_solver as ps,trellis
from .complete_panel import digits
from .folding_checks import diagonal,scramble
from .phase_checks import rejects
from .sudoku import search,singles,start
from .sudoku_checks import EXAMPLES,valid


def twist(n):
    q = n+1
    grid = list(diagonal(q))
    for i in range(n):
        grid[i*q*q+i*q] = q
        grid[i*q*q+n*q] = i+1
        grid[n*q*q+i*q] = (i+1)%n+1
    return tuple(grid)


def rotation():
    for n in (4,5):
        for seed in (0,19,42,93):
            q = n+1
            grid = twist(n)
            if seed:
                grid = scramble(grid,Random(seed),bool(seed%2))
            state,answers,info = bp.solve(grid)
            assert state=='sat' and info['lower']==info['minimum']==n-1
            if n==5:
                assert (info['profiles'],info['multisets'],info['surviving'])==(11,3003,64)
            for board in answers:
                valid(board,grid)
            oriented = bands.transpose(grid,q*q) if info['transposed'] else grid
            g,_ = bp.compress(oriented,q*q,q,info['band'])
            proof = json.loads(json.dumps(info['proof']))
            assert mf.margins(ps.replay(g,proof))==g
            assert ps.minimum(g,info['proof']['axes'],limit=2) is None
            for field in ('code','words','entry'):
                bad = deepcopy(proof)
                if field=='code':
                    bad['code'][0] = n
                elif field=='words':
                    bad['words'][0] = bad['words'][1]
                else:
                    bad['words'][0][0] = bad['words'][0][1]
                rejects(ps.replay,g,bad)
            if not seed:
                print('Twisted side',q*q,{k:v for k,v in info.items() if k!='proof'})
                saved = proof
    print('Eight replay checks, 24 damaged certificates rejected')
    return saved


def tagged(m):
    n = 1<<m
    k = n-1
    names = list(product(range(n),range(k),range(k)))
    rng = Random(3187)
    X,Y,Z = [{x:(i,j) for x,j in zip(names,rng.sample(range(len(names)),len(names)))}
             for i in range(3)]
    g = {}
    for u,v,w in names:
        for i,t in enumerate(range(1,n)):
            for b in (0,t):
                mf.edge(g,X[u,v,w],Y[u^b,(v+i)%k,w],1)
                mf.edge(g,X[u,v,w],Z[u^b,v,(w+i)%k],1)
                mf.edge(g,Y[u,v,w],Z[u^b,(v-i)%k,(w+i)%k],1)
    return g


def embed(g):
    """Realize regular unit margins inside one occupied Sudoku band."""
    X,Y,Z = mf.axes(g)
    n = len(X)
    k = len(g[X[0]])//2
    q = 2*n-k
    cells = [[0]*q for i in range(q)]
    def factors(A,B):
        adj = [[j for j,b in enumerate(B) if b not in g[a]] for a in A]
        for h in range(n,q):
            match = bands.matching(adj)
            for i,j in enumerate(match):
                adj[i].remove(j)
                yield h,i,j
        assert not any(adj)
    for h,i,j in factors(X,Y):
        cells[i][j] = h+1
    for h,i,z in factors(X,Z):
        cells[i][h] = z+1
    for h,j,z in factors(Y,Z):
        cells[h][j] = z+1
    for i,j in product(range(n,q),repeat=2):
        cells[i][j] = n+1+(i+j-2*n)%(q-n)
    band = [cells[i][j] if c==0 else c*q+1+(i+j)%q
            for i,j,c in product(range(q),repeat=3)]
    assert bands.masks(band,q*q,q)
    graph,slots = bp.compress(band,q*q,q,0)
    label = lambda v: (v[0],v[1]+int(v[0]==2))
    assert graph=={label(x):{label(y):w for y,w in row.items()} for x,row in g.items()}
    answer,info = ps.discover(graph)
    for ((_,i),(_,j),(_,z)),w in answer.items():
        assert w==1
        band[slots[i,j].pop()] = z
    assert 0 not in band and bands.masks(band,q*q,q)
    print('Sudoku side',q*q,'occupied band only, checked',len(band),'cells,',len(slots),'holes')


def growing():
    for m in (2,3):
        g = tagged(m)
        k = (1<<m)-1
        n = (1<<m)*k*k
        table,info = ps.discover(g)
        assert mf.margins(table)==g and info['blocks']==info['binary']==n*k
        assert info['free']==n*k//2 and info['width']==0
        assert ps.local(g,0,1,4096) is None
        print('Shuffled tags',m,'axis size',n,info)
        if m==2:
            embed(g)


def support():
    left,right = set(range(3)),set(range(3,6))
    for mask in range(512):
        edges = {x:{y for y in right if mask>>(3*x+y-3)&1} for x in left}
        ref = {tuple(enumerate(p)) for p in permutations(sorted(right))
               if all(y in edges[x] for x,y in enumerate(p))}
        pieces = list(ps.blocks(left,right,edges,6))
        got = [tuple(sorted(e for row in t for e in row)) for t in product(*pieces)]
        assert len(got)==len(ref) and set(got)==ref
    left,right = set(range(200)),set(range(200,400))
    edges = {x:{200+x,200+(x^1)} for x in left}
    for i in range(2,200,2):
        edges[i].add(200+i-1)
    assert ps.matchings(left,right,edges,2) is None
    pieces = list(ps.blocks(left,right,edges,2))
    assert len(pieces)==100 and all(len(row)==2 for row in pieces)
    print('All 512 local graphs on 3+3 vertices, connected chain of 100 binary choices')


def capacities():
    rng = Random(618)
    stats = Counter()
    for _ in range(200):
        g = {}
        choices = []
        xs,ys = [],[]
        for z in range(3):
            k = rng.randrange(1,4)
            X,Y = [rng.sample(range(3),k) for _ in range(2)]
            xs.extend(X)
            ys.extend(Y)
            for x,y in zip(X,Y):
                mf.edge(g,(0,x),(2,z),1)
                mf.edge(g,(1,y),(2,z),1)
            choices.append([list(zip(X,p)) for p in permutations(Y)])
        rng.shuffle(ys)
        demand = Counter(zip(xs,ys))
        for (x,y),w in demand.items():
            mf.edge(g,(0,x),(1,y),w)
        good = any(Counter(p for row in rows for p in row)==demand for rows in product(*choices))
        for axis in (0,1):
            t,info = ps.local(g,axis,64,4096)
            assert (t is not None)==good and (not good or mf.margins(t)==g)
        stats[good] += 1
    print('200 balanced tables tested in both directions against digit permutations',dict(stats))


def grids():
    full = search(*start((0,)*16),limit=289)
    assert len(full)==288
    rng = Random(3807)
    stats = Counter()
    for i in range(300):
        grid = [v if rng.randrange(3)==0 else 0 for v in rng.choice(full)]
        if i%2:
            grid[rng.randrange(16)] = rng.randrange(1,5)
        good = [t for t in full if all(not x or x==y for x,y in zip(grid,t))]
        result = ps.count_live(*start(grid))
        assert result.count==len(good) and len(set(result.solutions))==min(2,len(good))
        assert set(result.solutions)<=set(good)
        stats[min(2,result.count)] += 1
    print('300 4x4 exact counts verified against 288 completions by capped multiplicity',dict(stats))


def archive():
    log = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    cases = digits(list(EXAMPLES)+[line.split()[-2] for line in log])
    assert len(set(cases))==len(cases)==57
    stats,methods = Counter(),Counter()
    for i,grid in enumerate(cases,1):
        live = singles(*start(grid))
        old = trellis.count_live(9,live,limit=4096)
        new = ps.count_live(9,live)
        ref, = search(*start(grid))
        for t in (old,new):
            if t is not None and t.count is not None:
                assert t.count==1 and t.solutions==(ref,)
        stats[old.count is not None,new is not None] += 1
        if old.count is None and new is not None:
            print('Additional archive case',i,'peak',new.peak)
            assert complete.solve(grid,algebra=False).method=='profile trellis'
        res = complete.solve(grid)
        assert res.status=='unique' and res.solutions==(ref,)
        methods[res.method] += 1
    print('57 after singles, (cell trellis, matching trellis)',dict(stats))
    print('Combined classifier',dict(methods))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    text = json.dumps(rotation(),separators=(',',':'))+'\n'
    path = Path(__file__).with_name('profile_proof.json')
    if '--write' in sys.argv:
        path.write_text(text)
    assert path.read_text()==text
    growing()
    support()
    capacities()
    grids()
    archive()
