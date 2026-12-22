"""Recover the exact union of failures as a low-degree polynomial, if one exists."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import comb

from parity_sets import basis
from .nonlinear import remainder
from .xor_events import good


def subsets(indices,degree):
    for size in range(1,min(len(indices),degree)+1):
        for part in combinations(indices,size):
            yield frozenset(part)


def term_count(n,d):
    return sum(comb(n,i) for i in range(1,min(n,d)+1))


def moments(rows,point,local):
    """Return a cached oracle for probabilities of simultaneous violations."""
    @lru_cache(None)
    def all_good(group):
        if not group:
            return Fraction(1)
        if len(group)<=3:
            return good(rows,point,local,sorted(group))
        changes = {}
        offset = 0
        choices = []
        for i in sorted(group):
            choices.append(tuple((x^point[i])<<offset for x in rows[i]))
            for j,v in local[i].items():
                changes[j] = changes.get(j,0) ^ (v<<offset)
            offset += max([point[i].bit_length(),rows[i][-1].bit_length()]+
                          [v.bit_length() for v in local[i].values()])
        piv = basis(changes.values())
        hits = 0
        for xs in product(*choices):
            # Different coordinates occupy disjoint bit ranges.
            hits += not remainder(sum(xs),piv)
        return Fraction(hits,1<<len(piv))

    @lru_cache(None)
    def bad(group):
        return 1+sum((-1)**len(part)*all_good(part)
                     for part in subsets(sorted(group),len(group)))
    return bad


def linear(matrix):
    """One exact solution of a consistent augmented system, zeroing free columns."""
    pivots = []
    n = len(matrix)
    for j in range(n):
        i = len(pivots)
        pick = next((r for r in range(i,n) if matrix[r][j]),None)
        if pick is None:
            continue
        matrix[i],matrix[pick] = matrix[pick],matrix[i]
        scale = matrix[i][j]
        row = [Fraction(x,scale) for x in matrix[i]]
        matrix[i] = row
        for r in range(n):
            if r!=i and matrix[r][j]:
                a = matrix[r][j]
                matrix[r] = [x-a*y for x,y in zip(matrix[r],row)]
        pivots.append(j)
    if any(row[-1] for row in matrix[len(pivots):]):
        raise ArithmeticError('inconsistent normal equations')
    x = [Fraction(0)]*n
    for i,j in enumerate(pivots):
        x[j] = matrix[i][-1]
    return x


def fit(bad,keys):
    return linear([[bad(i|j) for j in keys]+[bad(i)] for i in keys])


def prune(rows,point,local,active,degree):
    """Use the same projection on the event that an option is selected.

    If a combination of failure products equals one throughout that slice,
    no solution uses the option. The zeroth moment here is its mass.
    """
    bad = moments(rows,point,local)
    out = list(rows)
    for i in active:
        keys = list(subsets([j for j in active if j!=i],degree))
        keep = []
        for x in rows[i]:
            changed = rows[:i]+((x,),)+rows[i+1:]
            without = moments(changed,point,local)
            @lru_cache(None)
            def sliced(s):
                # F_i in the modified system is exactly "value is not x".
                return bad(s)-without(s|{i})
            mass = sliced(frozenset())
            if not mass or any(sliced(frozenset([j]))==mass for j in active if j!=i):
                continue
            coef = fit(sliced,keys)
            # Orthogonality gives E[Q R^2] = E[Q R].
            error = mass-sum(a*sliced(s) for a,s in zip(coef,keys))
            if error:
                keep.append(x)
        if not keep:
            return None
        out[i] = tuple(keep)
    return tuple(out)


def polynomial(rows,point,local,active,degree):
    """Return the success polynomial and its mean, or None if degree is insufficient."""
    bad = moments(rows,point,local)
    keys = list(subsets(active,degree))
    a = fit(bad,keys)
    residual = {frozenset():Fraction(1)}
    residual.update((i,-x) for i,x in zip(keys,a) if x)
    # Check E[R^2 F_i] = 0 separately for every nontrivial failure F_i.
    for i in active:
        if sum(x*y*bad(s|t|{i}) for s,x in residual.items() for t,y in residual.items()):
            return None
    probability = sum(x*bad(s) for s,x in residual.items())
    return residual,probability


def recover(rows,point,local,dimension,residual):
    """The polynomial is already verified on every affine assignment."""
    for j in range(dimension):
        changes = [(i,a.pop(j)) for i,a in enumerate(local) if j in a]
        bad = moments(rows,point,local)
        score = sum(x*bad(s) for s,x in residual.items())
        if not score:
            for i,delta in changes:
                point[i] ^= delta
    return tuple(point)
