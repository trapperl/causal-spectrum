"""Independent finite checks of equations from greedy_windows.md."""
from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt

from .greedy_history_checks import attach, flats, scorer


def telescope():
    count = 0
    for m in range(1, 9):
        for y in product((0, 1), repeat=m):
            if not any(y):
                continue
            total = cost = 0
            for mask in range(1 << m):
                prefix = 1
                for j, bit in enumerate(y):
                    if mask >> j & 1:
                        total += 2*prefix*bit
                        cost += 2
                        prefix *= 1-2*bit
            assert total == 1 << m and cost == m << m
            count += 1
    print("Parity telescopes:", count)


def reciprocal():
    # Two top-pair failures and a complete bottom-pair cover.
    checks = [(4, 0), (2, 0)]+[(0, b) for b in range(4)]
    candidates = sorted({attach(x, 64, j, b) for j, b in checks for x in flats(4)})
    old = []
    while True:
        rho, gain = scorer(old, 64)
        if not rho:
            break
        assert rho <= F(36, 36+len(old))
        best = max(candidates, key=gain)
        decrement = gain(best)/64
        assert decrement*36 >= rho*rho
        old.append(best)
        assert len(old) <= 64
    print("Reciprocal bound on greedy steps:", len(old))


def blocks():
    # Toy blocks test the formula only. Small sizes do not meet the
    # concentration estimates needed for the asymptotic construction.
    n = 8
    M = 4*n
    active = ((0, 1), (2, 4))
    indices = {z for group in active for z in group}
    pairs = {3: (0, 1), 5: (1, 3), 6: (0, 2), 7: (1, 2)}

    def indicator(points):
        return tuple(int(i in points) for i in range(M))

    span = []
    for z in range(n):
        if z in indices:
            span.extend(indicator([4*z+c]) for c in (1, 2, 3))
        else:
            a, b = pairs[z]
            span.append(indicator([4*z+a, 4*z+b]))
            span.extend(indicator([4*z+c]) for c in range(4) if c not in (a, b))
    assert len(span) == 3*n
    count = 0
    for step in range(len(active)+1):
        rho, gain = scorer(span, M)
        assert rho*M == 2*(len(active)-step)
        for i, j in combinations(range(4), 2):
            # Coordinates on a pair are affine, so the complete dictionary
            # on the support is the list of signed flats on four bits.
            for local in flats(4):
                a = [0]*M
                for z in range(n):
                    a[4*z+i], a[4*z+j] = local[2*z:2*z+2]
                dot = sum(a[4*z] for group in active[step:] for z in group)
                den = sum(a[4*z]**2 for z in indices)
                den -= sum(F(sum(a[4*z] for z in group)**2, len(group))
                           for group in active[:step])
                den += sum(F((a[4*z+p]-a[4*z+q])**2, 2)
                           for z, (p, q) in pairs.items())
                assert gain(a) == (F(dot*dot, den) if den else 0)
                count += 1
        if step < len(active):
            col = indicator([4*z for z in active[step]])
            assert gain(col) == len(active[step])
            span.append(col)
    print("Projected block gains checked:", count)


def parameter_checks():
    for d in (2**24, 2**28, 2**32):
        # Symbolic powers for the large N terms. At t <= 3k/2, the
        # expectation in the intersection bound is below one.
        k = (d**10-1).bit_length()
        m = 1 << k
        assert 3*k < d
        error = 8*(d*d+1)*(1 << ((3*k+3)//4))
        a = m+error
        assert a*8*a < m*(8*a+2*m-a)
        # Larger flats: a^2/|D| <= 128(d^4 / sqrt(m) + 1).
        ratio = 128*(F(d**4, isqrt(m))+1)
        assert 24*ratio < m
        # Exponential union bound for the random block pairs, using
        # 2^(1/4) * 3/4 < 2^(-1/8).
        assert (d+2)*(d+3)+1+(d+2)+(d+2)*(d+1)//2+3 < m//12
    print("Large-parameter arithmetic passed")


if __name__ == "__main__":
    telescope()
    reciprocal()
    blocks()
    parameter_checks()
