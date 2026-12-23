"""An independent exact check for 036 using coefficients instead of interpolation.

A monomial u**a v**b is represented by a pair (a,b).  Use the coordinates
288*x and 288*y to make every intermediate coefficient an integer.
"""
from collections import defaultdict

from trio_math import _warps


def times(left, right):
    result = defaultdict(int)
    for (i, j), a in left.items():
        for (k, l), b in right.items():
            result[i+k, j+l] += a*b
    return result


def lift(p, q, s, t, k):
    """Powers of observed coordinates after the linear map divided by 12."""
    x = {(1, 0): 24*p, (0, 1): 24*q}
    y = {(1, 0): 24*s, (0, 1): 24*t, (2, 0): -k*p*p,
         (1, 1): -2*k*p*q, (0, 2): -k*q*q}
    one = {(0, 0): 1}
    a, b = [one], [one]
    for _ in range(4):
        a.append(times(a[-1], x))
        b.append(times(b[-1], y))
    return [{key: v*288**(4-degree) for key, v in times(a[degree-i], b[i]).items()}
            for degree in (2, 3, 4) for i in range(degree+1)]


def expansion(features, w):
    total = defaultdict(int)
    for term, c in zip(features, w):
        if c:
            for key, z in term.items():
                total[key] += z*c
    return {k: v for k, v in total.items() if v}


def check(base, rows, totals):
    """Recompute the decisions for each of the three search budgets and edited rates."""
    counts = {k: dict.fromkeys(ms, 0) for k, ms in totals.items()}
    for row, (p, q, s, t, k) in zip(rows, _warps(base, len(rows)).tolist()):
        before, after = lift(12, 0, 0, 12, k), lift(p, q, s, t, k)
        for name, rate, w in [('quartic', row[0], row[1:13]), ('small', row[0], row[13:25]),
                              ('quadratic', row[25], row[26:])]:
            left = expansion(before, w)
            right = {key: 144*z for key, z in expansion(after, w).items()}
            good = bool(left) and {key: rate*z for key, z in left.items()} == right
            reject = bool(left) and {key: (rate+1)*z for key, z in left.items()} != right
            counts['proved'][name] += good
            counts['rate'][name] += rate == p*t-q*s
            counts['reject'][name] += reject
            counts['joint'][name] += good and reject
    for group, arms in counts.items():
        for name, hits in arms.items():
            if totals[group][name] != dict(correct=hits, n=len(rows)):
                raise ValueError('036 polynomial expansion disagrees with '+group+'/'+name)
