"""Exact replay for pinned fractional support followed by integer feasibility.

SciPy proposes a primal/dual pair. No decision relies on a floating tolerance.
All groups are positive exact-one, all coordinates occur, pins are zero or one.
"""
from fractions import Fraction
from math import lcm
from . import arithmetic


def homogeneous(rows, n, pins):
    """Equations B z = 0, z=(candidate values, scale), z >= 0."""
    for row in rows:
        yield {**{j: 1 for j in row}, n: -1}
    for j, value in pins:
        yield {j: 1, n: -value}


def integers(values):
    fractions = [Fraction(float(x)).limit_denominator(10**6) for x in values]
    scale = lcm(*(f.denominator for f in fractions))
    return [int(f*scale) for f in fractions]


def verify(eqs, z, y):
    """Verify the union of positive supports, including the scale variable."""
    w = [0]*len(z)
    for row, multiplier in zip(eqs, y, strict=True):
        if sum(z[i]*a for i, a in row.items()):
            raise ArithmeticError("inexact primal")
        for i, a in row.items():
            w[i] += multiplier*a
    if any(x < 0 or v < 0 or x+v == 0 for x, v in zip(z, w)):
        raise ArithmeticError("support not certified")
    return frozenset(i for i, x in enumerate(z) if not x)


def support(eqs, n):
    """Propose z>=0, Bz=0, w=B^T y>=0, z+w>=1. Check in integers."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import eye, hstack, vstack, csr_matrix
    m = len(eqs)
    b = np.zeros((m, n+1))
    for i, row in enumerate(eqs):
        for j, a in row.items():
            b[i, j] = a
    b = csr_matrix(b)
    zero = csr_matrix((n+1, n+1))
    mat = vstack((hstack((zero, -b.T)), hstack((-eye(n+1), -b.T))))
    result = linprog(np.zeros(n+1+m), A_ub=mat, b_ub=np.r_[np.zeros(n+1), -np.ones(n+1)],
                     A_eq=hstack((b, csr_matrix((m, m)))), b_eq=np.zeros(m),
                     bounds=[(0, None)]*(n+1) + [(None, None)]*m, method="highs")
    if not result.success:
        raise ArithmeticError("no verified support proposal")
    return verify(eqs, integers(result.x[:n+1]), integers(result.x[n+1:]))


def test(rows, n, pins):
    if any(len(row) != len(set(row)) for row in rows):
        raise ValueError("expected distinct variables within each group")
    eqs = list(homogeneous(rows, n, pins))
    zeros = support(eqs, n)
    if n in zeros:
        return "fractional"
    linear = [({j: a for j, a in row.items() if j != n}, -row.get(n, 0)) for row in eqs]
    linear.extend(({i: 1}, 0) for i in sorted(zeros))
    try:
        expressions = arithmetic.parameterize(n, linear)
    except arithmetic.Inconsistent:
        return "integer"
    if not all(sum(expressions[i][1]*a for i, a in row.items()) == rhs for row, rhs in linear):
        raise ArithmeticError("integer reconstruction failed")
    return "survives"
