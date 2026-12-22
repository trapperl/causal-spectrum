"""Checks for the path compression theorem and the limit of count exchange."""
from fractions import Fraction
from itertools import combinations,product
from math import comb
from random import Random

from .arithmetic import Inconsistent
from .census import close,exchange
from .invent_integer import invariants
from .path_laws import representatives


def small():
    rng = Random(963)
    tested = 0
    for _ in range(180):
        n = rng.randint(1,7)
        sizes = tuple(rng.randint(2,4) for _ in range(n))
        layers = [[(u,t,v) for u,t,v in product(range(3),range(q),range(3))
                   if rng.random()<.19] for q in sizes]
        actual = {(u,()) for u in range(3)}
        for edges in layers:
            actual = {(v,w+(t,)) for k,w in actual for u,t,v in edges if u==k}
        words = {w for _,w in actual}
        sample = representatives(layers)
        assert sample<=words and bool(sample)==bool(words)
        if not sample:
            continue
        keys,laws = invariants(sizes,tuple(sorted(sample)))
        for w in words:
            for m,c in laws:
                v = c[0]+sum(a for (i,x),a in zip(keys,c[1:]) if w[i]==x)
                assert (v%m if m else v)==0
        tested += len(words)
    print('180 small layered graphs, checked',tested,'distinct accepted words against learned laws')


def large():
    for m in (2,3,5):
        n = 80
        layers = [[(r,x,(r+x)%m) for r in range(m) for x in range(2)
                   if (i or r==0) and (i<n-1 or (r+x)%m==0)] for i in range(n)]
        sample = representatives(layers)
        assert all(len(w)==n and sum(w)%m==0 for w in sample)
        keys,laws = invariants((2,)*n,tuple(sorted(sample)))
        assert laws==((m,(0,)+(1,)*n),)
        print('length',n,'accepted',sum(comb(n,k) for k in range(0,n+1,m)),
              'representatives',len(sample),'inferred modulus',m)


def compile_counts(eqs):
    # A ternary exactly-one factor gets one partial and three full columns.
    # For a binary factor add a fixed empty column too.
    factors = []
    domains = {x:{0,7} for eq in eqs for x in eq}
    for j,eq in enumerate(eqs):
        ports = [(j,k) for k in range(7-len(eq))]
        domains.update({x:{v} for x,v in zip(ports,(1,7,7,7,0))})
        factors.append((7,4,5,list(eq)+ports))
    return factors,domains


def cycles():
    triangle = [['a','b'],['b','c'],['a','c']]
    for extra in [False,True]:
        eqs = [edge+(['x'] if extra else []) for edge in triangle]
        factors,domains = compile_counts(eqs)
        assert close(factors,domains)==(domains,0)
        if extra:
            out = exchange(factors,domains)
            assert out['x']=={7} and all(out[t]=={0} for t in 'abc')
            print('guarded odd cycle stalled locally, integer exchange recovered the unique port tuple')
        else:
            try:
                exchange(factors,domains)
            except Inconsistent:
                print('odd cycle stalled locally, integer exchange refuted it')
            else:
                raise AssertionError('failed to detect odd cycle')


def limit():
    # Off or a proper three-coloring of K4. Auxiliary bits split the
    # four-term exactly-one condition into two three-term conditions.
    eqs = []
    for i in range(4):
        eqs.extend([[f'{i}r',f'{i}g',f'p{i}'],[f'p{i}',f'n{i}'],[f'n{i}',f'{i}b','off']])
    for i,j in combinations(range(4),2):
        for c in 'rgb':
            eqs.append([f'{i}{c}',f'{j}{c}',f's{i}{j}{c}'])
    factors,domains = compile_counts(eqs)
    assert exchange(factors,domains)==domains
    assert all(len(set(colors))<4 for colors in product('rgb',repeat=4))
    # Independent nonnegative rational witnesses, one per requested bit value.
    seen = {x:set() for eq in eqs for x in eq}
    for pin in [None]+list(product(range(4),'rgb')):
        v = {'off':int(pin is None)}
        for i in range(4):
            for c in 'rgb':
                if pin is None:
                    x = 0
                elif i==pin[0]:
                    x = int(c==pin[1])
                else:
                    x = Fraction(int(c!=pin[1]),2)
                v[f'{i}{c}'] = x
            v[f'p{i}'] = 1-v[f'{i}r']-v[f'{i}g']
            v[f'n{i}'] = 1-v[f'p{i}']
        for i,j in combinations(range(4),2):
            for c in 'rgb':
                v[f's{i}{j}{c}'] = 1-v[f'{i}{c}']-v[f'{j}{c}']
        assert all(0<=x<=1 for x in v.values())
        assert all(sum(v[x] for x in eq)==1 for eq in eqs)
        for x in v:
            seen[x].add(v[x])
    assert all({0,1}<=values for values in seen.values())
    print('individual fractional witnesses for both values of',len(seen),'ports')
    print('guarded K4, unique Boolean port assignment,',len(eqs),
          'factors, no count or integer label deletion')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    small()
    large()
    cycles()
    limit()
