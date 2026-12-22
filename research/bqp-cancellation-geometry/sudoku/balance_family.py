"""Affine lines with two types of local constraints, compiled to ordinary Sudoku."""
from itertools import product
from .unique_family import Board,compile_graph

HIGH = tuple(w for w in product(range(2),repeat=7) if sum(w) in (0,5,6))
LOW = tuple(w for w in product(range(2),repeat=7) if sum(w)<=3)


def blocks(d):
    if type(d)!=int or d<2:
        raise ValueError('dimension must be at least two')
    points = list(product(range(7),repeat=d))
    ids = {p:i for i,p in enumerate(points)}
    for v in points[1:]:
        k = next(j for j,x in enumerate(v) if x)
        if v[k]!=1:
            continue
        for p in points:
            if p[k]==0:
                line = tuple(ids[tuple((a+t*b)%7 for a,b in zip(p,v))] for t in range(7))
                yield line,LOW if k==d-1 else HIGH


def system(d,uniform=None):
    values = [True]*(7**d)
    eqs = []
    for line,words in blocks(d):
        if uniform is not None:
            words = uniform
        start = len(values)
        values.extend(not any(w) for w in words)
        eqs.append(tuple(range(start,len(values))))
        for k,j in enumerate(line):
            eqs.append((j,)+tuple(start+h for h,w in enumerate(words) if w[k]))
    return eqs,values


def graph(d,uniform=None):
    g = compile_graph(*system(d,uniform))
    n = 7**d
    degree = (n-1)//6
    for j,(left,right) in enumerate(g.source[:n]):
        color = g.color.pop((left,right))
        for _ in range(256+5*degree*j):
            v = g.node(0,1)
            g.edge(left,v,color)
            g.edge(v,v,1-color)
            left = v
        g.edge(left,right,color)
        g.source[j] = left,right
    g.check()
    return g


def puzzle(d=2,uniform=None):
    return Board(graph(d,uniform))
