"""Exhaustive small oracles for the common solver, its projections and moments."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from random import Random
from . import xor_solver as xs, xor_events as events, xor_moments as moments
from . import encodings_xor as enc
from .nonlinear import remainder
from parity_sets import basis


def oracle(rows):
    live = {0}
    for r in rows:
        live = {x^y for x in live for y in r}
    return live


def small():
    rng = Random(2723)
    counts = Counter()
    for j in range(1500):
        bound = 1<<rng.randint(1,7)
        rows = tuple(tuple(sorted(set(rng.choices(range(bound),k=rng.randint(1,6)))))
                     for _ in range(rng.randrange(8)))
        target = rng.randrange(bound)
        solutions = oracle(rows)
        truth = target in solutions
        arity = j%4
        for pairs in (False,True):
            result = xs.solve(rows,target,arity=arity,pairs=pairs,trees=j%3!=0,
                              degree=j%3)
            assert result.status==('sat' if truth else 'unsat')
            if truth:
                assert xs.total(r[i] for r,i in zip(rows,result.indices,strict=True))==target
        counts[result.status] += 1
        spaces = []
        for rev in (False,True):
            reduced,t,records = xs.closure(rows,target,arity,rev)
            h = basis(d for *_,step in records for d in step)
            spaces.append(h)
            assert all({v^d for v in solutions}==solutions for d in h)
            assert (t in oracle(reduced))==truth
            assert not xs.closure(reduced,t,arity)[2]
            if truth:
                v = next(v for v in product(*reduced) if xs.total(v)==t)
                lifted = xs.lift(rows,v,records)
                assert xs.total(lifted)==target
                assert all(a in r for r,a in zip(rows,lifted,strict=True))
        a,b = spaces
        assert len(a)==len(b) and all(not remainder(x,b) for x in a)
    print('1500 raw problems, with and without pair preprocessing,',dict(counts))
    print('1500 forward/reverse closure comparisons, all spaces and lifted witnesses checked')


def affine_checks():
    rng = Random(7450)
    checked = exact = certified = 0
    while checked<160:
        n = rng.randint(2,5)
        rows = tuple(tuple(sorted(rng.sample(range(8),rng.randint(2,5)))) for _ in range(n))
        target = rng.randrange(8)
        result = xs.affine(rows,target)
        if not result:
            continue
        point,local,d = result
        if d>9:
            continue
        failures = []
        assignments = set()
        for bits in range(1<<d):
            v = tuple(p^xs.total(x for j,x in change.items() if bits>>j&1)
                      for p,change in zip(point,local))
            assert xs.total(v)==target
            assignments.add(v)
            failures.append({i for i,x in enumerate(v) if x not in rows[i]})
        assert len(assignments)==1<<d
        success = Fraction(failures.count(set()),len(failures))
        _,cost = xs.scores(rows,point,local)
        active = [i for i,c in enumerate(cost) if c]
        bad = moments.moments(rows,point,local)
        for group in moments.subsets(range(n),n):
            assert bad(group)==Fraction(sum(group<=f for f in failures),1<<d)
        value,edges,weights = events.tree(rows,point,local,cost)
        assert value>=1-success
        assert events.exact(rows,point,local,edges,weights)==(value==1-success)
        if value==1-success:
            exact += 1
        degree = checked%3+1
        p = moments.polynomial(rows,point,local,active,degree)
        # Independent criterion: dimension of the feature space on *observed*
        # failure patterns, with and without the desired column.
        patterns = set(map(frozenset,failures))
        keys = list(moments.subsets(active,degree))
        columns = [[Fraction(s<=f) for f in patterns] for s in keys]
        def rank(vectors):
            piv = {}
            for v in vectors:
                while any(v):
                    j = next(i for i,c in enumerate(v) if c)
                    if j not in piv:
                        piv[j] = [x/v[j] for x in v]
                        break
                    v = [x-v[j]*y for x,y in zip(v,piv[j])]
            return len(piv)
        expressive = rank(columns)==rank(columns+[[Fraction(bool(f)) for f in patterns]])
        assert (p is not None)==expressive
        if p:
            certified += 1
            residual,mean = p
            assert mean==success
            for f in patterns:
                assert sum(a for s,a in residual.items() if s<=f)==int(not f)
            if mean:
                v = moments.recover(rows,point,local,d,residual)
                assert xs.total(v)==target and all(x in r for x,r in zip(v,rows))
        checked += 1
    print('160 enumerated affine spaces, tight trees',exact,'exact polynomials',certified)


def corners():
    assert xs.solve([],0).status=='sat'
    assert xs.solve([],1).status=='unsat'
    assert xs.solve([[]],0).status=='unsat'
    assert xs.solve([[1,1],[1,1]],0).status=='sat'
    for obj,status in [(enc.sat3(1,[()]),'unsat'),(enc.sat3(1,[(1,-1)]),'sat'),
                       (enc.sat3(3,[(-1,), (1,)]),'unsat'),
                       (enc.coloring(1,[(0,0)]),'unsat'),(enc.coloring(2,[]),'sat'),
                       (enc.sudoku([1,1]+[0]*14),'unsat')]:
        assert xs.solve(obj.rows,obj.target).status==status
    print('empty, duplicate, contradictory, loop and repeated variable cases passed')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    corners()
    small()
    affine_checks()
