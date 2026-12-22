"""Independent checks of the degree-obstruction construction. Standard library."""
from itertools import product
from random import Random

from .unique_family import Board, Graph, compile_graph, example, torus


def count_colorings(g):
    """Exhaust all edge choices on small instances without assuming twin symmetry."""
    left = [set(p) for p in g.palette]
    right = [set(p) for p in g.palette]
    source = {edge:i for i,edge in enumerate(g.source)}
    found = []
    def visit(todo,bits):
        if not todo:
            assert not any(left) and not any(right)
            found.append(bits)
            return
        edge = min(todo,key=lambda ij:len(left[ij[0]] & right[ij[1]]))
        i,j = edge
        for c in sorted(left[i] & right[j]):
            left[i].remove(c)
            right[j].remove(c)
            visit(todo-{edge}, bits | ((c << source[edge]) if edge in source else 0))
            left[i].add(c)
            right[j].add(c)
    visit(set(g.color),0)
    return sorted(found)


def wiring():
    tests = [[[0,1]],[[0,1,2]],[[0,1,2,3]],[[0,1],[0,2],[0,3]],
             [[0,1,2],[2,1,3]],[[0,1],[1,2],[0,1,2]],[[0,1,2,3,4,5]]]
    for clauses in tests:
        n = max(max(c) for c in clauses)+1
        expected = [i for i in range(1<<n)
                    if all(sum((i>>x)&1 for x in c)==1 for c in clauses)]
        assert expected
        g = compile_graph(clauses,[(expected[0]>>x)&1 for x in range(n)])
        assert count_colorings(g)==expected
    print('All edge colorings matched satisfying assignments once each on',len(tests),'small systems')


def padding():
    # All cells of a small Sudoku. Two possible assignments on four holes.
    g = Graph()
    g.node(0,1)
    g.node(0,1)
    for i,j in product(range(2),repeat=2):
        g.edge(i,j,i^j)
    b = Board(g)
    assert b.side==256
    cells = [[b.cell(i,j,True) for j in range(b.side)] for i in range(b.side)]
    holes = [(i,j) for i in range(b.side) for j in range(b.side) if not b.cell(i,j)]
    assert len(holes)==4

    def valid():
        allowed = set(range(1,b.side+1))
        if any(set(r)!=allowed for r in cells) or any(set(c)!=allowed for c in zip(*cells)):
            return False
        for i in range(0,b.side,b.box):
            for j in range(0,b.side,b.box):
                if {cells[i+x][j+y] for x in range(b.box) for y in range(b.box)}!=allowed:
                    return False
        return True

    assert valid()
    choices=[]
    for i,j in holes:
        known = {b.cell(i,k) for k in range(b.side)} | {b.cell(k,j) for k in range(b.side)}
        choices.append(set(range(1,b.side+1))-known)
    count = 0
    for values in product(*choices):
        for (i,j),a in zip(holes,values):
            cells[i][j]=a
        count += int(valid())
    assert count==2
    print('Full 256 x 256 padding example verified, exactly two completions for a two-color cycle')


def field():
    # F4 elements are 0, 1, w and w+1. Addition is XOR. Nonzero powers are cyclic.
    powers = (1,2,3)
    def mul(a,b):
        return powers[(powers.index(a)+powers.index(b))%3] if a and b else 0
    def char(labels,x):
        return powers[sum(a*b for a,b in zip(labels,x))%3]
    states = list(product(range(3),repeat=4))
    for z in states:
        s = 0
        for x in states:
            s ^= char(z,x)
        assert s == int(not any(z))
    for signs in product((1,-1),repeat=4):
        for charge in range(3):
            for x in states:
                if sum(a*b for a,b in zip(signs,x))%3==charge:
                    continue
                # Every point mass on an invalid local tuple reduces to zero.
                for last in ((0,0,0),(1,2,0),(1,1,2)):
                    z=(0,)+last
                    s=0
                    for i in range(3):
                        f=tuple((a+i*b)%3 for a,b in zip(z,signs))
                        s ^= mul(char(f,tuple(-a for a in x)),powers[(charge*i)%3])
                    assert not s
    print('Fourier orthogonality and local charge cancellations passed over F4')


def gauge():
    rng=Random(84013)
    m=13
    edges,star=torus(m)

    def normalize(p,vertices):
        rows=set(range(m))-{v//m for v in vertices}
        cols=set(range(m))-{v%m for v in vertices}
        vals={x for v,x in enumerate(p) if v//m in rows or v%m in cols}
        assert len(vals)==1
        base=vals.pop()
        return (p[0]-base)%3

    def sub(a,b):
        return tuple((x-y)%3 for x,y in zip(a,b))

    for _ in range(1500):
        sets=[set(rng.sample(range(m*m),3)) for i in range(3)]
        if rng.randrange(2):
            sets[0].add(0)
        p=[tuple(rng.randrange(3) if i in S else 0 for i in range(m*m)) for S in sets]
        a,b,c=sets
        ab=normalize(sub(p[0],p[1]),a|b)
        ac=normalize(sub(p[0],p[2]),a|c)
        bc=normalize(sub(p[1],p[2]),b|c)
        assert (ab+bc)%3==ac
        assert ab==normalize(sub(p[0],p[1]),a|b|{rng.randrange(m*m)})
    # Check the opposite incidences of each edge.
    assert len(edges)==2*m*m and all(len(v)==4 for v in star)
    for i,(u,v) in enumerate(edges):
        assert (i,1) in star[u] and (i,-1) in star[v]
    print('1500 normalized difference checks and all torus incidences passed')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    wiring()
    padding()
    field()
    gauge()
    example()
