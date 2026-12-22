"""Exact verifier checks, counterexample moments, and small solution controls."""
from itertools import product
from fractions import Fraction
from random import Random
from . import combined, squares
from .sudoku import start, search, read
from .arithmetic import Inconsistent


def exact(a):
    a = [list(map(Fraction,row)) for row in a]
    while a:
        p = a[0][0]
        if p<=0:
            return False
        a = [[v-row[0]*u/p for v,u in zip(row[1:],a[0][1:])] for row in a[1:]]
    return True


def verifier():
    rng = Random(78416)
    hits = 0
    for i in range(500):
        n = rng.randint(1,8)
        b = [[rng.randint(-10,10) for j in range(n)] for j in range(n)]
        a = [[sum(x*y for x,y in zip(r,s)) for s in b] for r in b]
        a[-1][-1] += rng.choice([-500,-30,0,1])
        if squares.positive(a):
            assert exact(a)
            hits += 1
    assert not squares.positive([[1,1],[1,1]])
    assert not squares.positive([[1,2],[2,1]])
    print('500 matrices checked, certified positive',hits)


def small():
    rng = Random(357)
    accepted = rejected = missed = 0
    for _ in range(100):
        n = 7
        rows = []
        for i in range(rng.randint(2,5)):
            rows.append(tuple(x*rng.choice([-1,1]) for x in rng.sample(range(1,n+1),3)))
        pin = rng.choice(rows[0])*rng.choice([-1,1])
        def true(bits):
            def holds(x):
                return bits[abs(x)-1]==int(x>0)
            return holds(pin) and all(sum(map(holds,g))==1 for g in rows)
        feasible = any(true(bits) for bits in product((0,1),repeat=n))
        try:
            w,_ = squares.discover(rows,pin,steps=40)
        except Inconsistent:
            assert not feasible
            rejected += 1
            continue
        if w is not None:
            assert not feasible and squares.verify(rows,pin,w)
            accepted += 1
        elif not feasible:
            missed += 1
    print('100 signed cases, SOS proofs',accepted,'integer refutations',rejected,'unknown on impossible',missed)
    assert accepted>0
    boards = search(*start((0,)*16),limit=289)
    assert len(boards)==288
    for i in range(80):
        g = [x if rng.randrange(4)==0 else 0 for x in rng.choice(boards)]
        if i%2:
            g[rng.randrange(16)] = rng.randint(1,4)
        options = [b for b in boards if all(not x or x==y for x,y in zip(g,b))]
        mask,_ = combined.deduce(g,attempts=2,steps=12)
        for b in options:
            assert not start(b)[1]&~mask
        if read(4,mask):
            assert options==[read(4,mask)]
    print('80 partial 4x4 boards preserve every completion')
    status,_,trace = combined.solve((0,)*16,attempts=0,fallback=True)
    assert status=='multiple'
    print('Empty 4x4',status,trace)


def witness():
    # Numerators of K with common denominator 250. The two PSD conditions are
    # I-K >= 0 and I+10K >= 0. Check them by integer congruence elimination.
    def psd(a):
        while a:
            if a[0][0]<0:
                return False
            p = a[0][0]
            if not p:
                if any(a[0]):
                    return False
                a = [r[1:] for r in a[1:]]
                continue
            from math import gcd
            a = [[v*p-r[0]*u for v,u in zip(r[1:],a[0][1:])] for r in a[1:]]
            div = gcd(*(v for r in a for v in r)) or 1
            a = [[v//div for v in r] for r in a]
        return True
    def num(i,j):
        return 11 if i//5!=j//5 else 15 if (i-j)%5 in (2,3) else 0
    k = [[num(i,j) for j in range(25)] for i in range(25)]
    for i,r in enumerate(k):
        assert sum(r)==250
        assert all(r[5*(i//5)+(i+d)%5]==0 for d in (-1,0,1))
    for scale in (-1,10):
        assert psd([[250*(i==j)+scale*v for j,v in enumerate(r)] for i,r in enumerate(k)])
    print('11 demands on five cycles, exact PSD moment checks passed')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    witness()
    verifier()
    small()
