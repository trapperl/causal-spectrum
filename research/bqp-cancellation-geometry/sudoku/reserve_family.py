"""Construct hidden load thresholds from a list of forbidden tuples."""
from collections import Counter
from itertools import combinations,product
from random import Random
from . import global_family
from .global_counts import Law


def chain(n,conflict=True):
    """Only zero can propagate from the left. Optionally exclude it at the right."""
    if n<4:
        raise ValueError('need four or more coordinates')
    bad = []
    for i in range(n-2):
        for a,b,c in product(range(3),repeat=3):
            if (c!=(a+b)%3 or i==0 and (a or b) or conflict and i==n-3 and not c):
                bad.append(((i,a),(i+1,b),(i+2,c)))
    return bad


def dense(n):
    """All triple sums vanish modulo three except one with a shifted target."""
    return [tuple(zip(scope,values)) for scope in combinations(range(n),3)
            for values in product(range(3),repeat=3)
            if sum(values)%3!=int(scope==(0,1,2))]


def requests(n,k,bad):
    """Three pools for each coordinate, one small request per forbidden tuple."""
    edges = [tuple(3*i+v for i,v in pattern) for pattern in bad]
    degree = Counter(j for row in edges for j in row)
    if (k<2 or set(degree)!=set(range(3*n)) or
            any(len(e)<3 or len({j//3 for j in e})!=len(e) for e in edges)):
        raise ValueError('need all values represented, and distinct coordinates per tuple')
    price = max(2,max(degree.values()))
    high = [tuple(range(3*i,3*i+3)) for i in range(n) for _ in range(3*k-2)]
    return price,[price]*len(high)+[1]*len(edges),high+edges


def system(n,k,bad):
    price,costs,eligible = requests(n,k,bad)
    return global_family.system(2*price*k,[2*c for c in costs],pools=3*n,
                                eligible=eligible,compact=True)


def interface(n,k,bad,seed):
    """Direct shuffled resource input, without the much larger Sudoku compilation."""
    price,costs,eligible = requests(n,k,bad)
    rng = Random(seed)
    pools = [{} for _ in range(3*n)]
    rows = []
    ids = list(range(1,1+sum(map(len,eligible))))
    rng.shuffle(ids)
    for c,choices in zip(costs,eligible):
        row = []
        for j in choices:
            x = ids.pop()
            pools[j][x] = c
            row.append(x)
        rng.shuffle(row)
        rows.append(row)
    rng.shuffle(rows)
    rng.shuffle(pools)
    laws = []
    for weights in pools:
        space = k*price
        cap = 0
        for w in sorted(weights.values()):
            if w>space:
                break
            space -= w
            cap += 1
        laws.append(Law(weights,k*price,cap))
    return rows,laws
