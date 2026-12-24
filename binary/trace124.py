"""Rank change times from a completed first search. No simulator or answer key."""
from fractions import Fraction

from beam124 import steps


NAMES = ('time', 'distance_7', 'near_5', 'near_9', 'near_13', 'gap_before',
         'gap_after', 'gap_change', 'gap_dip', 'parents_before', 'parents_now',
         'parents_after', 'parent_change', 'horizon_time', 'error_time', 'error_gap')
RIDGE = 8192
SCALE = 256


def _clip(n):
    return min(8, max(-8, n))


def _contrast(a, b):
    """Signed relative difference in eighths. A zero pair gives zero."""
    return (1 if a >= b else -1)*(8*abs(a-b)//max(a, b, 1))


def features(trace, error, depth, t):
    if (len(trace) != depth-1 or t not in steps(depth) or type(error) is not int
            or not 0 <= error <= 2304):
        raise ValueError('Invalid trace, error or step')
    # Entries t-2, t-1, t and t+1 are from the completed *original* pass.
    (g0, _), (g1, p1), (g, p), (g2, p2) = trace[t-3:t+1]
    trend = _contrast(g+g2, g0+g1)
    time = _clip(t-7)
    severity = _clip((error-512)//32)
    def near(k):
        return max(0, 8-2*abs(t-k))
    return (time, abs(time), near(5), near(9), near(13),
            _contrast(g, g1), _contrast(g2, g), trend, _contrast(2*g, g1+g2),
            4*(p1-6), 4*(p-6), 4*(p2-6), 2*(p2-p1),
            time if depth == 32 else -time, severity*time//8, severity*trend//8)


def choose(weights, trace, error, depth):
    def score(t):
        x = features(trace, error, depth, t)
        return sum(a*b for a, b in zip(x, weights, strict=True))
    return max(steps(depth), key=score)  # earliest on exact ties


def fit(gram, rhs):
    """Positive definite integer system, solved exactly and rounded once."""
    p = len(NAMES)
    rows = [[int(v)+RIDGE*int(i == j) for j, v in enumerate(row)]+[int(rhs[i])]
            for i, row in enumerate(gram)]
    # Fraction-free elimination. At step k the denominator is the prior pivot.
    previous = 1
    for k in range(p-1):
        pivot = rows[k][k]
        for i in range(k+1, p):
            for j in range(k+1, p+1):
                num = pivot*rows[i][j]-rows[i][k]*rows[k][j]
                rows[i][j], remainder = divmod(num, previous)
                if remainder:
                    raise ArithmeticError('Nonintegral elimination step')
        previous = pivot
    beta = [0]*p
    for i in reversed(range(p)):
        rest = sum(rows[i][j]*beta[j] for j in range(i+1, p))
        beta[i] = Fraction(rows[i][-1]-rest, rows[i][i])
    return [round(v*SCALE) for v in beta]
