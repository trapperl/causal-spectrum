"""Networks with hidden obstructions. The solver never receives the split."""
from .phase_family import polarity,sparse_frozen


def join(left,right):
    a,e = left
    b,f = right
    return a+b, list(e)+[(a+i,a+j) for i,j in f]+[(0,a)]


def attached(q=37,t=4):
    return join(polarity(q),sparse_frozen(t))


def weave(base):
    """Two copies outside a bipartite double cover, with two perfect matchings."""
    n,edges = base
    out = []
    for i,j in edges:
        out.extend([(i,j),(3*n+i,3*n+j),(n+i,2*n+j),(n+j,2*n+i)])
    for i in range(n):
        out.extend([(i,n+i),(2*n+i,3*n+i)])
    return 4*n,out


def wheel():
    """Seven-cycle plus hub, with one redundant row that has two neighbors."""
    return 9,[(i,(i+1)%7) for i in range(7)]+[(7,i) for i in range(7)]+[(8,0),(8,2)]


def petals(count):
    """Pentagons sharing a single central row, with private leaves at every row."""
    n = 1+4*count
    edges = [(i,n+i) for i in range(n)]
    for a in range(1,n,4):
        ring = (0,a,a+1,a+2,a+3,0)
        edges.extend(zip(ring,ring[1:]))
    return 2*n,edges
