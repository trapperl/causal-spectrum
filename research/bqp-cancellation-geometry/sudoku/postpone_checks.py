"""Brute force checks of every approved projection, and graph stress tests."""
from collections import Counter
from itertools import combinations, product
from random import Random
from .postpone import discover, reduce_network
from .postpone_cycle import certifies, restore
from .universal import enhanced
from .sudoku import bitlist
from .xor_checks import oracle
from .xor_solver import total


def valid(values, allowed):
    return all(allowed[a] & b for a,b in combinations(values,2))


def solutions(keys, groups, allowed):
    return (a for a in product(*(bitlist(groups[i]) for i in keys)) if valid(a,allowed))


def networks():
    rng = Random(70936)
    stats = Counter()
    def audit(path,groups,allowed):
        rest = [i for i in groups if i not in path]
        internal = list(solutions(path,groups,allowed))
        for partial in solutions(rest,groups,allowed):
            assert any(valid(partial+part,allowed) for part in internal)
            stats['extensions'] += 1
        stats['audited'] += 1

    for _ in range(1200):
        n = rng.randrange(1,8)
        groups = {i:((1<<rng.randint(1,3))-1)<<(i*3) for i in range(n)}
        allowed = {x:x for x in bitlist(sum(groups.values()))}
        density = rng.uniform(.25,1)
        for i,j in combinations(groups,2):
            for a,b in product(bitlist(groups[i]),bitlist(groups[j])):
                if rng.random()<density:
                    allowed[a] |= b
                    allowed[b] |= a
        feasible = {sum(x) for x in solutions(groups,groups,allowed)}
        result = reduce_network(groups,allowed,stats,audit=audit,cycle_width=3)
        if result is False:
            assert not feasible
        elif result is not None:
            assert result in feasible
    print('1200 binary networks',dict(stats))


def cycle_audit():
    rng = Random(718)
    stats = Counter()
    for _ in range(500):
        n = rng.randint(3,7)
        path = tuple(range(n))
        groups = {i:7<<(i*3) for i in range(n+2)}
        allowed = {x:sum(groups.values()) for x in bitlist(sum(groups.values()))}
        for i in path:
            for j in [(i+1)%n,n+rng.randrange(2)]:
                for a,b in product(bitlist(groups[i]),bitlist(groups[j])):
                    if rng.random()<.24:
                        allowed[a] &= ~b
                        allowed[b] &= ~a
        if certifies(path,groups,allowed,stats):
            stats['accepted'] += 1
            for outside in solutions((n,n+1),groups,allowed):
                chosen = restore(tuple(groups[i] for i in path),sum(outside),allowed)
                assert all((chosen & g).bit_count()==1 for g in groups.values())
                assert valid(tuple(bitlist(chosen)),allowed)
                stats['restored'] += 1
    assert 0<stats['accepted']<500
    print('500 random cycle certificates',dict(stats))


def raw():
    rng = Random(7306)
    c = Counter()
    for _ in range(1500):
        bound = 1<<rng.randint(1,7)
        rows = tuple(tuple(rng.choices(range(bound),k=rng.randint(1,5)))
                     for i in range(rng.randrange(8)))
        target = rng.randrange(bound)
        truth = target in oracle(rows)
        r = discover(rows,target,trials=4,cycle_width=3)
        c[r.status] += 1
        if r.status!='unknown':
            assert (r.status=='sat')==truth
            if truth:
                assert total(row[j] for row,j in zip(rows,r.indices,strict=True))==target
    print('1500 raw XOR systems',dict(c))


def edge_rows(n,edges):
    masks = [0]*n
    bits = []
    for i,j in edges:
        b = 1<<(2*len(bits))
        masks[i] |= b
        masks[j] |= b
        bits.append(b)
    return tuple(tuple(m*x for x in (1,2,3)) for m in masks+bits)


def families():
    for n in (3,5,8,16,32):
        rows = edge_rows(2*n,product(range(n),range(n,2*n)))
        assert discover(rows,drop=False).status=='unknown'
        r = discover(rows)
        assert r.status=='sat' and r.stats['dropped']==2*n
        print('complete bipartite',n,r.status,r.stats)
    for n in (7,11,16,32):
        rows = edge_rows(2*n,((i,n+(i+d)%n) for i in range(n) for d in (0,1,3)))
        first = discover(rows)
        assert first.status=='unknown' and not first.stats.get('dropped')
        r = discover(rows,cycle_width=3)
        assert r.status=='sat' and r.stats['cycles']==1
        print('cubic bipartite',n,first.status,r.status,r.stats)
    pairs = list(combinations(range(5),2))
    edges = [(i,j) for i,j in combinations(range(10),2) if not set(pairs[i]) & set(pairs[j])]
    witness = next(c for c in product(range(3),repeat=10) if all(c[i]!=c[j] for i,j in edges))
    r = enhanced(edge_rows(10,edges),search=False)
    assert r.status=='unknown'
    print('Petersen',r.status,'verified coloring',witness)
    r = enhanced(edge_rows(4,combinations(range(4),2)),search=False)
    assert r.status=='unknown'
    print('K4',r.status,'impossible with three colors')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    networks()
    cycle_audit()
    raw()
    families()
