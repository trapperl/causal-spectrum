"""Exact accounting for repeated uniform thinning and a short-word bound."""
from fractions import Fraction as F

from collective_influence import plan


def flatten(m, stop, rule=plan):
    """Merge all arrivals at each length before charging its replacement.

    rule(n) supplies (weights by length, certified absolute error, one-norm)
    valid on every n-chain, including chains in the promise gap. An unavailable
    strict reduction leaves the whole length as a terminal question.
    Returns (terminal coefficients, certified error, replacement charges).
    """
    if type(m) is not int or type(stop) is not int or not 0 <= stop <= m:
        raise ValueError("require integer 0 <= stop <= m")
    coeff = [F(0)] * m + [F(1)]
    charges = {}
    for n in range(m, stop, -1):
        if not coeff[n]:
            continue
        weights, error, _ = rule(n)
        if not 1 <= len(weights) <= n+1 or error < 0:
            raise ValueError("invalid length rule")
        if len(weights) == n+1:
            continue
        mass, coeff[n] = coeff[n], F(0)
        charges[n] = abs(mass) * F(error)
        for j, w in enumerate(weights):
            coeff[j] += mass * F(w)
    while len(coeff) > 1 and not coeff[-1]:
        coeff.pop()
    return tuple(coeff), sum(charges.values(), F(0)), charges


def direct_plan(m, cutoff):
    """One stage in the proven range. Smaller cutoffs need a separate check."""
    if (type(m) is not int or type(cutoff) is not int or
            not 1 <= cutoff <= m or cutoff**2 < 256*m):
        raise ValueError("require 16 sqrt(m) <= cutoff <= m")
    k = (12*m + cutoff-1)//cutoff
    rates = [1-F(3*i, k*(k+1)) for i in range(1, k+1)]
    weights, radius, norm = plan(m, rates)
    assert len(weights)-1 <= cutoff and radius + F(1,16) < F(1,3)
    assert norm <= k*8**k
    return weights, radius, norm


def gap_squared(d, length):
    """Rational upper bound on the squared sign difference of the hidden pair.

    Optimizes 2 exp(-2 d lambda) cosh(lambda)^length over lambda >= 0.
    At least one middle test is necessary in addition to the 2d crossings.
    """
    if type(d) is not int or type(length) is not int or d < 1 or length < 0:
        raise ValueError("positive depth and nonnegative word length required")
    h = 2*d
    if length <= h:
        return F(0)
    return 4 * F(length, length+h)**(length+h) * F(length, length-h)**(length-h)


def residual_squared(m, weights):
    """Uniform squared error bound from the disk polynomial, for any weights."""
    from math import comb
    if not 1 <= len(weights) <= m+1:
        raise ValueError("require lengths in 0..m")
    terms = [(j, F(w)/comb(m, j)) for j, w in enumerate(weights) if w]
    return sum((int(t == 0) - sum(a*comb(m-t, j) for j, a in terms))**2
               for t in range(m+1))


def refit(m, lengths, bits=24):
    """Least squares on selected lengths, dyadic rounding, exact recheck."""
    from math import comb
    js = sorted(set(lengths))
    if not js or js[0] < 0 or js[-1] > m or bits < 0:
        raise ValueError("invalid lengths or precision")
    # Unnormalized columns are integral. Distinct degrees imply full rank.
    cols = [[comb(m-t, j) for t in range(m+1)] for j in js]
    rows = [[sum(a*b for a, b in zip(u, v)) for v in cols]+[u[0]]
            for u in cols]
    n = len(js)
    # Fraction-free elimination of the positive definite normal equations.
    prev = 1
    for i in range(n):
        pivot = rows[i][i]
        for j in range(i+1, n):
            for h in range(i+1, n+1):
                rows[j][h] = (rows[j][h]*pivot-rows[j][i]*rows[i][h])//prev
        prev = pivot
    x = [F(0)]*n
    weights = [F(0)]*(js[-1]+1)
    scale = 1 << bits
    for i in reversed(range(n)):
        rhs = rows[i][-1]-sum(rows[i][j]*x[j] for j in range(i+1, n))
        x[i] = F(rhs, rows[i][i])
        weights[js[i]] = F(round(x[i]*cols[i][0]*scale), scale)
    return tuple(weights), residual_squared(m, weights)
