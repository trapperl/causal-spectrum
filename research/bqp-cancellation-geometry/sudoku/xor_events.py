"""Hunter's tree bound on violations in a uniform affine space over GF(2)."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from parity_sets import basis
from .nonlinear import remainder


def good(rows,point,local,I):
    """Exact probability of satisfying one, two or three restrictions jointly.

    Count allowed tuples in the projected affine space by quotienting its
    direction span. In the last component use a hash table rather than scanning.
    """
    if not 1<=len(I)<=3:
        raise ValueError('expected one to three indices')
    offset = 0
    shifts = []
    changes = {}
    for i in I:
        shifts.append(offset)
        for j,v in local[i].items():
            changes[j] = changes.get(j,0) ^ (v<<offset)
        offset += max([point[i].bit_length(),rows[i][-1].bit_length()]+
                      [v.bit_length() for v in local[i].values()])
    piv = basis(changes.values())
    counts = [Counter(remainder((x^point[i])<<s,piv) for x in rows[i])
              for i,s in zip(I,shifts)]
    if len(I)==1:
        hits = counts[0][0]
    elif len(I)==2:
        a,b = counts
        hits = sum(v*b[x] for x,v in a.items())
    else:
        a,b,c = sorted(counts,key=len)
        hits = sum(v*w*c[x^y] for x,v in a.items() for y,w in b.items())
    return Fraction(hits,1<<len(piv))


def joint(rows,point,local,i,j,fail):
    if local[i].keys().isdisjoint(local[j]):
        return fail[i]*fail[j]
    return fail[i]+fail[j]-1+good(rows,point,local,(i,j))


def tree(rows,point,local,fail):
    """Kruskal maximum intersection tree. Ignore identically satisfied events."""
    vertices = [i for i,p in enumerate(fail) if p]
    parent = {i:i for i in vertices}
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    weights = {(i,j):joint(rows,point,local,i,j,fail)
               for i,j in combinations(vertices,2)}
    value = sum(fail,Fraction(0))
    edges = []
    for i,j in sorted(weights,key=weights.get,reverse=True):
        a,b = root(i),root(j)
        if a!=b:
            parent[a] = b
            value -= weights[i,j]
            edges.append((i,j))
    return value,edges,weights


def exact(rows,point,local,edges,weights):
    """Do every pair's simultaneous failures force its whole tree path to fail?"""
    graph = {}
    for i,j in edges:
        graph.setdefault(i,[]).append(j)
        graph.setdefault(j,[]).append(i)
    for source in graph:
        stack = [(source,None,())]
        while stack:
            i,parent,path = stack.pop()
            if source<i and weights[source,i]:
                for k in path:
                    # P(fail source, fail i, good k) by inclusion-exclusion.
                    def p(*indices):
                        return good(rows,point,local,indices)
                    if p(k)-p(source,k)-p(i,k)+p(source,i,k):
                        return False
            for j in graph[i]:
                if j!=parent:
                    stack.append((j,i,path+(i,) if i!=source else ()))
    return True


def round_tree(rows,point,local,dimension,edges):
    """Condition a fixed nonnegative integer potential, one free bit at a time."""
    terms = {i for e in edges for i in e}
    def score():
        fail = {i:1-good(rows,point,local,(i,)) for i in terms}
        return sum(fail.values())-sum(joint(rows,point,local,i,j,fail) for i,j in edges)
    for j in range(dimension):
        affected = [(i,c.pop(j)) for i,c in enumerate(local) if j in c]
        if not affected:
            continue
        old = score()
        for i,x in affected:
            point[i] ^= x
        if score()>old:
            for i,x in affected:
                point[i] ^= x
    return tuple(point)
