"""Post-protocol stress case with uniform degree and no repeated variable pairs."""
from itertools import product
from random import Random
from .invent_transfer import full_rank, previous, check_freeze
from .invent import solve


def network(n,q):
    triples = [(i,(i+1)%n,(i+3)%n) for i in range(n)]
    assert full_rank(triples,n,2) and q in (2,4,8)
    rng = Random(f'{check_freeze()}/regular/{n}/{q}')
    hidden = [rng.sample(range(q),q) for _ in range(n)]
    sol = tuple(rng.randrange(q) for _ in range(n))
    tables = []
    for scope in triples:
        rhs = sum(hidden[i][sol[i]] for i in scope)%q
        rows = [t for t in product(range(q),repeat=3)
                if sum(hidden[i][x] for i,x in zip(scope,t))%q==rhs]
        tables.append((scope,rows))
    return (q,)*n,tables,sol


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for n,q in [(11,4),(17,4),(23,4)]:
        sizes,rows,sol = network(n,q)
        status,ans,stats = solve(sizes,rows,degree=1)
        assert status=='sat' and ans==sol
        print('regular',n,q,'learner',status,stats,flush=True)
        old,result = previous(sizes,rows)
        assert old=='unknown' or result==sol
        print('previous',old,flush=True)
