"""Small exhaustive controls and exact checks for the two proof families."""
from itertools import combinations, product
from random import Random

from . import combined, overlap as o, weave
from .square_checks import exact
from .sudoku import start, search, read


def graph(n,edges,target,weight=None):
    adj = [set() for _ in range(n)]
    for x,y in edges:
        adj[x].add(y)
        adj[y].add(x)
    return o.Model(target,weight or (1,)*n,adj,())


def explicit(m):
    """List simple odd cycles just on tiny graphs, once in each orientation pair."""
    cycles = []
    def visit(path):
        for v in m.adj[path[-1]]:
            if v==path[0] and len(path)%2 and path[1]<path[-1]:
                cycles.append(path)
            elif v>path[0] and v not in path:
                visit(path+[v])
    for i in range(len(m.weight)):
        visit([i])
    if not cycles:
        return None,set()
    g = min(map(len,cycles))
    tiny = [c for c in cycles if len(c)==g]
    edges = {tuple(sorted((v,c[i-1]))) for c in tiny for i,v in enumerate(c)}
    return (g,len(tiny),tuple(sum(i in c for c in tiny) for i in range(len(m.weight)))),edges


def controls():
    rng = Random(9201)
    found = 0
    for trial in range(180):
        n = rng.randint(2,8)
        edges = [e for e in combinations(range(n),2) if rng.random()<0.4]
        w = tuple(rng.randint(1,4) for i in range(n))
        opt = max(sum(a*b for a,b in zip(bits,w)) for bits in product(range(2),repeat=n)
                  if all(not bits[i] or not bits[j] for i,j in edges))
        m = graph(n,edges,opt+trial%2,w)
        used = set()
        assert (o.shortest(m,used),used)==explicit(m)
        for c in (o.counting(m),o.discover(m,prefer_shared=False),o.conditioned(m)):
            if c:
                assert opt<m.target and o.check(m,c)
                found += 1
    assert found
    print('180 weighted graphs, explicit cycles, edges and independent sets, certificates',found)
    # Overlapping demands can both be met by a single placement.
    ids,m = o.ordinary([(1,2),(1,3)],[(2,3)])
    assert m.weight[ids.index(1)]==2
    assert not o.discover(m) and not o.counting(m)
    assert o.verify(m,['weighted',1,[[1,'clique',[0,1,2]]]]) is False
    assert not o.verify(m,['weighted',1,[[2,'odd',[0,1,1]]]])
    print('shared placement and invalid cover controls passed')


def witnesses():
    for n,p,d,jump,w in [(13,5,28,5,[0,0,3,3,4,0,4]),(17,7,52,4,[0,0,4,6,0,6,3,3,4])]:
        a = [[w[min((i-j)%n,(j-i)%n)] for j in range(n)] for i in range(n)]
        assert all(sum(r)==d and min(r)>=0 for r in a)
        assert all(a[i][(i+s)%n]==0 for i in range(n) for s in (0,1,-1,jump,-jump))
        assert exact([[d*(i==j)+(p-1)*v for j,v in enumerate(r)] for i,r in enumerate(a)])
        print(n,'stochastic support and positive definiteness checked over rationals')


def families():
    for r in (1,6,11):
        n = 17*r
        q = (n-2)//5
        m = graph(n,weave.circular(n),2*q+1)
        c = o.direct(m)
        assert c and c[1]==5 and o.check(m,c)
        independent = {5*i+j for i in range(q) for j in (0,2)}
        assert len(independent)==2*q and all(not m.adj[i]&independent for i in independent)
        print(n,'resources, shortest cycles',c[2],'exact capacity',2*q)
    for k in (1,2,3,12):
        m = graph(13*k,weave.layers(k),4*k+1)
        parts = o.regions(m)
        assert len(parts)==k and all(len(part.weight)==13 for part in parts)
        for v in range(13):
            c = o.balanced(o.residual(parts[0],v))
            assert c[1:3]==[5,4] and c[4]==3 and c[-1]==10
        c = o.counting(m)
        assert c and o.check(m,c)
        if k>=2:
            assert all(2*len(o.residual(m,v).weight)>=5*(m.target-1) for v in range(13*k))
        independent = {i*13+j+i%2 for i in range(k) for j in (0,2,4,6)}
        assert len(independent)==4*k and all(not m.adj[i]&independent for i in independent)
        print(k,'layers, exact capacity',4*k,'certificate',c[0])
    # Four independent copies per position, all edges between adjacent positions.
    edges = [(4*i+x,4*((i+1)%31)+y) for i in range(31) for x,y in product(range(4),repeat=2)]
    m = graph(124,edges,61)
    assert o.shortest(m)==(31,4**31,(4**30,)*124)
    assert o.check(m,o.direct(m))
    print('124 vertices, cycles counted',4**31,'capacity 60')


def crossing():
    m = graph(169,weave.square_graph(),53)
    good = {13*i+j for i,j in product(range(13),repeat=2) if (i+j)%13 in (0,2,4,6)}
    assert len(good)==52 and all(not m.adj[i]&good for i in good)
    assert len(o.regions(m))==1
    lines = o.cycle_groups(m)
    assert len(lines)==26 and all(len(line)==13 for line in lines)
    assert all(sum(i in g for g in lines)==2 for i in range(169))
    proof = o.counting(m)
    assert proof[0]=='lines' and o.check(m,proof)
    assert not o.check(m,['lines',proof[1][1:]])
    print('169 vertices, 26 overlapping lines, 2 hits per vertex, exact capacity 52')
    hard = graph(169,weave.square_graph(True),53)
    assert o.shortest(hard)[0]==5 and o.cycle_groups(hard)==[list(range(169))]
    assert all(len(row)==10 for row in hard.adj)
    assert not o.counting(hard)
    assert not o.check(hard,proof)
    assert not o.discover(hard) and not o.discover(o.residual(hard,0))
    print('diagonal edges added, still at most 52, one group, unresolved as predicted')


def boards():
    rng = Random(75393)
    boards = search(*start((0,)*16),limit=289)
    assert len(boards)==288
    for i in range(100):
        grid = [x if rng.randrange(5)==0 else 0 for x in rng.choice(boards)]
        if i%2:
            grid[rng.randrange(16)] = rng.randrange(1,5)
        valid = [b for b in boards if all(not x or x==y for x,y in zip(grid,b))]
        mask,_ = combined.deduce(grid,attempts=2,covers=True,sos=False)
        assert all(not start(b)[1]&~mask for b in valid)
        if read(4,mask):
            assert valid==[read(4,mask)]
    print('100 partial 4x4 boards preserve every completion')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    witnesses()
    families()
    controls()
    crossing()
    boards()
