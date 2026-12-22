"""Recover two unnamed Latin operations from repeated clues in a Sudoku grid."""
from itertools import product
import json
import sys
from . import bands,focus,operations


def table(b,equal,budget):
    n = b*b
    parts = list(focus.pieces(equal,range(n)))
    if len(parts)<b:
        return
    color = {v:i for i,p in enumerate(parts) for v in p}
    adj = [set() for p in parts]
    for i,j in product(range(b),repeat=2):
        u = color[b*i+j]
        adj[u].update(color[b*i+k] for k in range(b) if k!=j)
        adj[u].update(color[b*k+j] for k in range(b) if k!=i)
        if u in adj[u]:
            return
    if len(parts)==b:
        values = list(range(b))
    else:
        _,values,_ = operations.entries(adj,[set(range(b))-{i} for i in range(b)],budget)
        if values is None:
            return
    return [[values[color[i*b+j]] for j in range(b)] for i in range(b)]


def check(grid,record):
    n,b = bands.shape(grid)
    u,v,labels = record['first'],record['second'],record['digits']
    g = [set(range(b))-{i} for i in range(b)]
    if (not operations.verifies(g,u) or not operations.verifies(g,v)
            or any(type(x)!=int for x in labels) or sorted(labels)!=list(range(1,n+1))):
        raise ValueError('invalid tables or digit labels')
    out = tuple(labels[b*u[i][s]+v[a][j]] for a,i,s,j in product(range(b),repeat=4))
    if bands.masks(out,n,b) is None or any(x and x!=y for x,y in zip(grid,out,strict=True)):
        raise ValueError('invalid completion')
    return out


def solve(grid,budget=128):
    n,b = bands.shape(grid)
    if bands.masks(grid,n,b) is None:
        return
    equal = [[set() for i in range(n)] for _ in range(2)]
    first = {}
    for (a,i,s,j),value in zip(product(range(b),repeat=4),grid,strict=True):
        if value:
            current = b*i+s,b*a+j
            old = first.setdefault(value,current)
            for g,x,y in zip(equal,current,old):
                g[x].add(y)
                g[y].add(x)
    u,v = [table(b,g,budget) for g in equal]
    if u is None or v is None:
        return
    labels = [0]*n
    for value,(x,y) in first.items():
        key = b*u[x//b][x%b]+v[y//b][y%b]
        if labels[key]:
            return
        labels[key] = value
    missing = iter(sorted(set(range(1,n+1))-set(labels)))
    record = dict(first=u,second=v,digits=[x or next(missing) for x in labels])
    return check(grid,record),record


if __name__=='__main__':
    hit = solve(json.load(sys.stdin))
    print(json.dumps(dict(status='sat',grid=hit[0],proof=hit[1]) if hit else dict(status='unknown')))
