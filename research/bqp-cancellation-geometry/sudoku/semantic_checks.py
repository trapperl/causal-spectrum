"""Exhaustive factorizations on four bits and random checks of witness recovery."""
from collections import Counter
from itertools import product
from random import Random

from .semantic_blocks import factors, semantic
from .alphabet_checks import feasible
from .alphabet_transfer import make


def factor_test():
    universe = list(product(range(2),repeat=4))
    c = Counter()
    for mask in range(1,1<<16):
        rows = [u for k,u in enumerate(universe) if mask>>k&1]
        pieces,reasons = factors(tuple(range(4)),rows)
        c[len(pieces)] += 1
        # Any exact two-way cut must be a union of the returned parts.
        for key in range(1,8):
            left = {j for j in range(4) if key>>j&1}
            right = set(range(4))-left
            a,b = (len({tuple(t[k] for k in part) for t in rows}) for part in (left,right))
            assert (a*b==len(rows))==all(left.issuperset(s) or left.isdisjoint(s) for s,_ in pieces)
        for reason in reasons:
            assert not any(all(t[j]==v for j,v in reason) for t in rows)
            for i,_ in reason:
                assert any(all(t[j]==v for j,v in reason if j!=i) for t in rows)
    print('65535 nonempty four-bit tables by factor count',dict(c),flush=True)


def random_test():
    rng = Random(25114)
    c = Counter()
    for _ in range(600):
        sizes = tuple(rng.randint(1,3) for _ in range(rng.randrange(7)))
        tables = []
        for j in range(rng.randrange(7)):
            scope = tuple(rng.sample(range(len(sizes)),rng.randint(0,min(4,len(sizes)))))
            points = list(product(*(range(sizes[i]) for i in scope)))
            tables.append((scope,rng.sample(points,rng.randint(0 if j==3 else 1,len(points)))))
        truth = feasible(sizes,tables)
        r = semantic(sizes,tables)
        if r['status']=='sat':
            assert r['answer'] in truth
        if r['status']=='unsat':
            assert not truth
        c[r['status']] += 1
    print('600 random networks',dict(c),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for sizes,data,code,truth in make(7,3):
        extra = tuple(((i,),[(j,) for j in range(d)]) for i,d in enumerate(sizes))
        r = semantic(sizes,data+extra)
        assert r['status']==truth
        print('earlier noise case',truth,r['status'],r['structure'],flush=True)
    factor_test()
    random_test()
