"""Layered graph controls for projections with a second input."""
from .tight_family import encode
from .unique_family import Board,compile_graph


def cycle(n):
    return n,[(i,(i+1)%n) for i in range(n)]


def layer(graph):
    n,edges = graph
    return 2*n+1,(edges+[(n+x,y) for i,j in edges for x,y in [(i,j),(j,i)]]
                  +[(n+i,2*n) for i in range(n)])


def tower(n,levels):
    g = cycle(n)
    for _ in range(levels):
        g = layer(g)
    return g


def options(graph,k):
    n,edges = graph
    return [[{(e,c) for e,pair in enumerate(edges) if i in pair}
             for c in range(k)] for i in range(n)]


def puzzle(n,levels):
    return Board(compile_graph(*encode(options(tower(n,levels),levels+2))))
