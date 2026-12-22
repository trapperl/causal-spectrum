"""Parity systems with no nonconstant one-placement conditional repair."""
from itertools import product
from .unique_family import Board,compile_graph

OFFSETS = (0,1,3,7,12)
WORDS = tuple(t for t in product((0,1),repeat=5) if sum(t)%2==0)


def scopes(m):
    if type(m)!=int or m<32 or m&(m-1):
        raise ValueError('use a power of two at least 32')
    return [tuple((i+d)%m for d in OFFSETS) for i in range(m)]


def system(m):
    """First m bits are complements of x. Each block selects an even word."""
    groups = []
    values = [True]*m
    for row in scopes(m):
        start = len(values)
        values.extend(t==WORDS[0] for t in WORDS)
        groups.append(tuple(range(start,start+16)))
        for k,j in enumerate(row):
            groups.append((j,)+tuple(start+h for h,t in enumerate(WORDS) if t[k]))
    return groups,values


def graph(m,marked=True):
    g = compile_graph(*system(m))
    if not marked:
        return g
    # An odd alternating path has the original endpoint colors. Give each
    # underlying bit two recognizable classes of equivalent placements.
    width = len(g.color)//m
    for j,(left,right) in enumerate(g.source[:m]):
        color = g.color.pop((left,right))
        for _ in range(width+6*j):
            v = g.node(0,1)
            g.edge(left,v,color)
            g.edge(v,v,1-color)
            left = v
        g.edge(left,right,color)
        g.source[j] = left,right
    g.check()
    return g


def puzzle(m):
    return Board(graph(m))
