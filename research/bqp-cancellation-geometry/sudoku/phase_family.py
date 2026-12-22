"""Controls for simultaneous maps. Only anonymous option conflicts reach the search."""
from itertools import combinations
from .capacity import ternary
from .unique_family import Board,compile_graph


def polarity(q):
    """For an odd prime, projective points of nonsquare norm, edges orthogonal."""
    squares = {a*a%q for a in range(q)}
    points = [(1,i,j) for i in range(q) for j in range(q)]
    points.extend((0,1,i) for i in range(q))
    points.append((0,0,1))
    pts = [(x,y,z) for x,y,z in points if (x*x+y*y+z*z)%q not in squares]
    return len(pts),[(i,j) for i,j in combinations(range(len(pts)),2)
                     if sum(a*b for a,b in zip(pts[i],pts[j]))%q==0]


def frozen(t):
    """Each vertex sees t copies of each other color in the planted coloring."""
    n = 4*t
    return 2*n,[(i,n+j) for i in range(n) for j in range(n) if i%4!=j%4]


def guarded(graph,k):
    n,edges = graph
    rows = [tuple([0]+[1+k*i+c for c in range(k)]) for i in range(n)]
    values = [True]+[False]*(k*n)
    for i,j in edges:
        for c in range(k):
            rows.append((1+k*i+c,1+k*j+c,len(values)))
            values.append(True)
    return ternary(rows,values)


def board(graph,k):
    return Board(compile_graph(*guarded(graph,k)))


def odd_bridge(n):
    """A bipartite core of degree four plus an edge closing a five-cycle."""
    if n<15:
        raise ValueError('need at least 15 indices on each side')
    return 2*n,[(i,n+(i+a)%n) for i in range(n) for a in (0,1,4,6)]+[(0,7)]


def petersen():
    labels = list(combinations(range(5),2))
    return 10,[(i,j) for i,j in combinations(range(10),2)
               if set(labels[i]).isdisjoint(labels[j])]


def sparse_frozen(t):
    """Remove short cycles while keeping t neighbors in each alternative color."""
    if type(t)!=int or t<1:
        raise ValueError('need a positive integer')
    offsets = []
    used = set()
    for residue in (1,2,3)*t:
        d = residue
        if offsets:
            d += 4*((offsets[-1]-d)//4+1)
        while any(d-x in used for x in offsets):
            d += 4
        used.update(d-x for x in offsets)
        offsets.append(d)
    n = 4*(offsets[-1]//2+1)
    return 2*n,[(i,n+(i+d)%n) for i in range(n) for d in offsets]
