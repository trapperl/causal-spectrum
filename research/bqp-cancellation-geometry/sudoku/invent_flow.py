"""Additional transfer test. Hidden value names and a global imbalance."""
from itertools import combinations,product
from random import Random
from .invent_transfer import previous, check_freeze
from .invent_integer import solve_integer
from .invent import solve


def flow(q,charge):
    # Vertices are pairs. Two disjoint pairs are adjacent.
    pairs = list(combinations(range(5),2))
    edges = [(i,j) for i,j in combinations(range(10),2) if not set(pairs[i]) & set(pairs[j])]
    rng = Random(f'{check_freeze()}/flow/{q}')
    code = [rng.sample(range(q),q) for _ in edges]
    tables = []
    for i in range(10):
        scope = tuple(e for e,pair in enumerate(edges) if i in pair)
        rows = [t for t in product(range(q),repeat=3)
                if sum((1 if edges[e][0]==i else -1)*code[e][v]
                       for e,v in zip(scope,t))%q==charge*(i==0)]
        tables.append((scope,rows))
    return (q,)*len(edges),tables


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for q in (3,4):
        for charge in (1,0):
            sizes,rows = flow(q,charge)
            for name,method in [('frozen',solve),('integer',solve_integer),('previous',previous)]:
                status,ans,*_ = method(sizes,rows)
                if status=='sat':
                    assert charge==0 and all(tuple(ans[i] for i in s) in r for s,r in rows)
                if status=='unsat':
                    assert charge==1
                print(q,'charge',charge,name,status,flush=True)
