"""Standard library checks. Run with assertions enabled from this directory."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random
from bqp_experiment_v5 import reference
from global_measurement import solve, _fold, _signed_sum, _Quadratic


def circuits():
    rng = Random(664)
    count = Counter()
    for i in range(2500):
        n = rng.randint(3,8)
        gs = []
        for _ in range(rng.randrange(3,45)):
            gate = rng.choice(['H','H','X','CX','CCX','CCX'])
            gs.append((gate,*rng.sample(range(n),dict(H=1,X=1,CX=2,CCX=3)[gate])))
        o = rng.randrange(n)
        z = solve(gs,o)
        p = reference(gs,o)[0]
        assert z['probability'] == p, (i,gs,o,p,z)
        count[z['method']] += 1
    print('Random native circuits including empty programs', dict(count))


def algebra():
    rng = Random(5813)
    for _ in range(400):
        n = rng.randint(1,9)
        a = _Quadratic(n)
        terms = [(rng.randrange(2 << n),rng.randrange(2 << n)) for j in range(13)]
        for u,v in terms:
            a.product(u,v)
        def term(x):
            y = (x << 1) | 1
            return (-1)**(sum((u & y).bit_count()*(v & y).bit_count()
                             for u,v in terms) % 2)
        assert a.average()[0] == F(sum(map(term,range(1<<n))),1<<n)
    for _ in range(400):
        n = rng.randint(1,9)
        poly = frozenset(sum(1 << j for j in rng.sample(range(n),rng.randrange(min(4,n)+1)))
                         for _ in range(rng.randrange(24)))
        expected = sum((-1)**(sum(x&m == m for m in poly) % 2) for x in range(1<<n))
        stats = {}
        p,l,k = _fold(poly,(1<<n)-1,stats)
        assert _signed_sum(p,l,0,1000000,12,stats)*(1<<k) == expected
    print('400 quadratic forms and 400 arbitrary sign polynomials matched direct sums')


def rotated():
    # Inject arbitrary real Clifford prefixes and suffixes around mutually
    # commuting sign tests. Interleaved linear changes can hide common literals.
    rng = Random(676)
    counts = Counter()
    for _ in range(600):
        n = rng.randint(3,9)
        def change(h):
            a,b = rng.sample(range(n),2)
            return rng.choice([('X',a), ('CX',a,b)]+[('H',a)]*h)
        gs = [('H',q) for q in range(n)] + [change(2) for j in range(3*n)]
        for j in range(12):
            a,b,t = rng.sample(range(n),3)
            gs += [change(0), ('H',t), ('CCX',a,b,t), ('H',t)]
        gs.extend(change(2) for j in range(3*n))
        o = rng.randrange(n)
        ans = solve(gs,o,fallback=False)
        assert ans['probability'] == reference(gs,o)[0]
        counts[ans['label']] += 1
    print('Rotated commuting programs, aggregate method only',dict(counts))


def limits():
    g = [('H',q) for q in range(4)]+[('CCX',0,1,2), ('CCX',2,1,3)]
    assert solve(g,3,fallback=False)['reason'] == 'noncommuting'
    assert solve(g,3)['probability'] == reference(g,3)[0]
    import global_measurement as gm
    try:
        _signed_sum({3},3,0,3,2,{})
    except gm._Budget:
        pass
    else:
        raise AssertionError('budget not enforced')
    assert solve([('X',1000000)],1000000)['probability'] == 1
    for gates in [[('CCX',0,0,1)],[('BAD',0)]]:
        try:
            solve(gates)
        except ValueError:
            continue
        raise AssertionError('invalid gate accepted')
    print('Noncommutation, budget, sparse labels and malformed gates checked')


if __name__ == '__main__':
    algebra()
    limits()
    circuits()
    rotated()
