"""Post-freeze integer discovery, construction, and falsification tests."""
from collections import Counter
from itertools import product
from random import Random
from .invent_integer import solve_integer, invariants
from .invent_transfer import cases, check_freeze
from .invent_flow import flow
from .invent import solve


def combined(sizes,rows):
    status,ans,stats = solve(sizes,rows)
    if status!='unknown':
        return status,ans,'binary'
    status,ans,stats = solve_integer(sizes,rows,construct=True)
    return status,ans,'integer'


def test():
    rng = Random(check_freeze())
    c = Counter()
    for _ in range(600):
        n = rng.randint(1,5)
        sizes = [rng.randrange(1,5) for _ in range(n)]
        tables = []
        for k in range(rng.randint(1,6)):
            scope = tuple(rng.sample(range(n),rng.randint(1,min(3,n))))
            dims = tuple(sizes[i] for i in scope)
            tuples = list(product(*map(range,dims)))
            rows = rng.sample(tuples,rng.randint(1,len(tuples)))
            tables.append((scope,rows))
            keys,laws = invariants(dims,tuple(rows))
            for t in rows:
                for m,coeff in laws:
                    val = coeff[0]+sum(a for (i,x),a in zip(keys,coeff[1:]) if t[i]==x)
                    assert (val%m if m else val)==0
        truth = [t for t in product(*map(range,sizes))
                 if all(tuple(t[i] for i in scope) in rows for scope,rows in tables)]
        for construct in [False,True]:
            status,ans,_ = solve_integer(sizes,tables,construct=construct)
            if status=='sat':
                assert ans in truth
            if status=='unsat':
                assert not truth
            c[construct,status] += 1
    print('600 independent small networks',dict(c))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    test()
    for label,sizes,tables,truth in cases():
        status,ans,stage = combined(sizes,tables)
        assert status==('sat' if truth else 'unsat') and ans==truth
        print(*label,status,stage)
        if label[0]=='A':
            alt,x,stats = solve_integer(sizes,tables,construct=True)
            assert alt==status and x==ans
            print(' integer only, learned moduli and counts',stats)
    for q in (3,4,5,6,7,8,9,10,12):
        for charge in (0,1):
            sizes,tables = flow(q,charge)
            status,ans,stats = solve_integer(sizes,tables,construct=True)
            assert status==('sat' if charge==0 else 'unsat')
            if ans is not None:
                assert all(tuple(ans[i] for i in s) in r for s,r in tables)
            print('flow',q,charge,status,stats)
