"""Follow-up after the frozen run. Learn the integer row lattice of an unnamed table."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import lcm
from .arithmetic import triangular, parameterize, Inconsistent


@lru_cache(512)
def invariants(sizes,rows):
    """Return (modulus, coefficients) on the constant followed by unary indicators.
    Modulus zero denotes ordinary equality. No list of trial moduli is required.
    """
    keys = [(i,x) for i,d in enumerate(sizes) for x in range(1,d)]
    def generators():
        for row in rows:
            yield {0:1, **{j:1 for j,(i,x) in enumerate(keys,1) if row[i]==x}},0
    piv = triangular(generators())
    n = len(keys)+1
    # Evaluate symbolic membership in the integer lattice by forward substitution.
    forms = [[Fraction(int(i==j)) for j in range(n)] for i in range(n)]
    out = []
    for j in range(n):
        if j in piv:
            row,_ = piv[j]
            w = [x/row[j] for x in forms[j]]
            for k,a in row.items():
                if k!=j:
                    forms[k] = [x-a*y for x,y in zip(forms[k],w)]
            scale = lcm(*(x.denominator for x in w))
            if scale>1:
                out.append((scale,tuple(int(scale*x)%scale for x in w)))
        else:
            scale = lcm(*(x.denominator for x in forms[j]))
            out.append((0,tuple(int(scale*x) for x in forms[j])))
    return tuple(keys),tuple(out)


def fits(forms,conditions):
    eqs = []
    for j,want in conditions:
        f,c = forms[j]
        eqs.append((f,want-c))
    try:
        parameterize(1+max((k for f,_ in eqs for k in f),default=-1),eqs)
    except Inconsistent:
        return False
    return True


def solve_integer(sizes,tables,*,construct=False):
    """One integer projection, using input table values only."""
    sizes = tuple(sizes)
    if any(type(d)!=int or d<1 for d in sizes):
        raise ValueError('invalid sizes')
    ids = {(i,x):j for j,(i,x) in enumerate((i,x) for i,d in enumerate(sizes)
                                             for x in range(1,d))}
    data = []
    eqs = []
    count = len(ids)
    stats = Counter()
    for scope,rows in tables:
        scope = tuple(scope)
        rows = tuple(sorted(set(map(tuple,rows))))
        if len(set(scope))!=len(scope) or any(not 0<=j<len(sizes) for j in scope):
            raise ValueError('invalid scope')
        dims = tuple(sizes[i] for i in scope)
        if any(len(t)!=len(scope) or any(not 0<=x<d for x,d in zip(t,dims)) for t in rows):
            raise ValueError('invalid tuple')
        if not rows:
            return 'unsat',None,dict(stats)
        data.append((scope,rows))
        keys,laws = invariants(dims,rows)
        for m,coeff in laws:
            row = {ids[scope[i],x]:w for (i,x),w in zip(keys,coeff[1:]) if w}
            if m:
                row[count] = -m
                count += 1
            eqs.append((row,-coeff[0]))
            stats[m] += 1
    try:
        forms = parameterize(count,eqs)
    except Inconsistent:
        return 'unsat',None,dict(stats)
    answer = []
    pins = []
    guessed = False
    for i,d in enumerate(sizes):
        choices = []
        for a in range(d):
            query = [(ids[i,x],int(a==x)) for x in range(1,d)]
            if fits(forms,pins+query):
                choices.append((a,query))
                if len(choices)==2:
                    break
        if not choices:
            return ('unknown' if guessed else 'unsat'),None,dict(stats)
        if len(choices)>1:
            if not construct:
                return 'unknown',None,dict(stats)
            guessed = True
            pins.extend(choices[0][1])
        answer.append(choices[0][0])
    if any(tuple(answer[i] for i in scope) not in rows for scope,rows in data):
        return ('unknown' if guessed else 'unsat'),None,dict(stats)
    return 'sat',tuple(answer),dict(stats)
