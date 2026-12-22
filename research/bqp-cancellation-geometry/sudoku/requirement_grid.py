"""Derive constraints on two unknown tables directly from Sudoku units and clues."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
import json
import sys

from . import bands, focus, operations


def layouts(full=False):
    """Two projections, up to output swap. Optionally allow one unrestricted output."""
    axes = range(4)
    choices = [p for k in (2,3) for p in combinations(axes,k)]
    if full:
        choices.append(tuple(axes))
    for p,q in combinations(choices,2):
        if len(set(p+q))==4:
            yield p,q


def indices(b,layout):
    if any(type(i)!=int for p in layout for i in p) or tuple(map(tuple,layout)) not in layouts(True):
        raise ValueError('invalid projections')
    def index(row,axes):
        x = 0
        for j in axes:
            x = b*x+row[j]
        return x
    return [tuple(index(row,p) for p in layout) for row in product(range(b),repeat=4)]


def merged(b,p,slots,links):
    adj = [set() for _ in range(b**len(p))]
    for i,j in links:
        x,y = slots[i],slots[j]
        adj[x].add(y)
        adj[y].add(x)
    ids = [0]*len(adj)
    for label,part in enumerate(focus.pieces(adj,range(len(adj)))):
        for x in part:
            ids[x] = label
    return ids


@dataclass
class Conditions:
    classes: list
    edges: list
    either: list

    def accepts(self,values):
        return (all(vals[x]!=vals[y] for graph,vals in zip(self.edges,values)
                    for x,row in enumerate(graph) for y in row)
                and all(any(vals[x]!=vals[y] for vals,(x,y) in zip(values,c))
                        for c in self.either))


def derive(grid,layout):
    """None proves this layout impossible. Otherwise return an exact system."""
    n,b = bands.shape(grid)
    slots = indices(b,layout)
    first,links = {},[]
    units = [[] for _ in range(3*n)]
    for i,d in enumerate(grid):
        if d:
            links.append((first.setdefault(d,i),i))
        r,c = divmod(i,n)
        for k in (r,n+c,2*n+b*(r//b)+c//b):
            units[k].append(i)
    classes = [merged(b,p,s,links) for p,s in zip(layout,zip(*slots))]
    cells = [tuple(ids[x] for ids,x in zip(classes,pair)) for pair in slots]
    edges = [[set() for _ in range(max(ids)+1)] for ids in classes]
    clauses = set()
    # Every unit, and one occurrence of each distinct clue, needs distinct pairs.
    for unit in units+[list(first.values())]:
        pairs = [cells[i] for i in unit]
        if len(set(pairs))!=len(pairs):
            return
        for graph,column in zip(edges,zip(*pairs)):
            count = Counter(column)
            if max(count.values())>b:
                return
            for x,y in combinations(count,2):
                if count[x]+count[y]>b:
                    graph[x].add(y)
                    graph[y].add(x)
        for (u,v),(w,z) in combinations(pairs,2):
            if w in edges[0][u] or z in edges[1][v]:
                continue
            if u==w or v==z:
                k,x,y = (1,v,z) if u==w else (0,u,w)
                edges[k][x].add(y)
                edges[k][y].add(x)
            else:
                clauses.add(((min(u,w),max(u,w)),(min(v,z),max(v,z))))
    either = sorted(c for c in clauses if all(y not in g[x] for g,(x,y) in zip(edges,c)))
    return Conditions(classes,edges,either)


def assign(req,b,budget):
    """Split on violated disjunctions only. Bound the sum of all coloring nodes."""
    colors = [set(range(b))-{x} for x in range(b)]
    stack = [req.edges]
    while stack and budget>0:
        graphs = stack.pop()
        values = []
        for graph in graphs:
            if len(graph)<=b:
                vals = list(range(len(graph)))
            else:
                _,vals,cost = operations.entries(graph,colors,budget)
                budget -= cost
                if vals is None:
                    break
            values.append(vals)
        if len(values)<2:
            continue
        for clause in req.either:
            if all(vals[x]==vals[y] for vals,(x,y) in zip(values,clause)):
                for k,(x,y) in enumerate(clause):
                    child = list(graphs)
                    child[k] = list(graphs[k])
                    child[k][x] = graphs[k][x]|{y}
                    child[k][y] = graphs[k][y]|{x}
                    stack.append(child)
                break
        else:
            return [[vals[i] for i in ids] for vals,ids in zip(values,req.classes)]


def keys(b,layout,tables):
    u,v = tables
    return [b*u[i]+v[j] for i,j in indices(b,layout)]


def check(grid,proof):
    """Independent replay needs no clause solver."""
    n,b = bands.shape(grid)
    layout,tables,digits = proof['layout'],proof['tables'],proof['digits']
    if (len(tables)!=2 or any(len(t)!=b**len(p) or any(
            type(x)!=int or not 0<=x<b for x in t) for p,t in zip(layout,tables))
            or any(type(x)!=int for x in digits) or sorted(digits)!=list(range(1,n+1))):
        raise ValueError('bad table or digit mapping')
    out = tuple(digits[i] for i in keys(b,layout,tables))
    if bands.masks(out,n,b) is None or any(x and x!=y for x,y in zip(grid,out,strict=True)):
        raise ValueError('invalid grid')
    return out


def solve(grid,budget=128):
    n,b = bands.shape(grid)
    if bands.masks(grid,n,b) is None:
        return
    for layout in layouts():
        req = derive(grid,layout)
        if req is None:
            continue
        tables = assign(req,b,budget)
        if tables is None:
            continue
        digits = [0]*n
        for d,k in zip(grid,keys(b,layout,tables)):
            if d:
                digits[k] = d
        missing = iter(sorted(set(range(1,n+1))-set(digits)))
        proof = dict(layout=layout,tables=tables,digits=[d or next(missing) for d in digits])
        return check(grid,proof),proof


def describe(puzzle):
    """Machine-readable preconditions, with no search over table entries."""
    n,b = bands.shape(puzzle)
    results = []
    for layout in layouts():
        req = derive(puzzle,layout)
        record = dict(layout=layout)
        if req is None:
            record['impossible'] = True
        else:
            record.update(classes=req.classes,either=req.either,
                          different=[[(i,j) for i,row in enumerate(g) for j in sorted(row) if i<j]
                                     for g in req.edges])
        results.append(record)
    return dict(alphabet=b,layouts=results)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--requirements',action='store_true',help=describe.__doc__)
    args = parser.parse_args()
    puzzle = json.load(sys.stdin)
    if args.requirements:
        print(json.dumps(describe(puzzle)))
    else:
        hit = solve(puzzle)
        print(json.dumps(dict(status='sat',grid=hit[0],proof=hit[1]) if hit else dict(status='unknown')))
