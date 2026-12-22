"""Exact small-cube checks for greedy_history.md. No changes to the solver."""
from fractions import Fraction as F
from functools import lru_cache
from math import gcd, lcm

from .xor_moments import linear


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def canonical(a):
    # Primitive integer vector, negative at its first nonzero position.
    scale = gcd(*a)
    if not scale:
        return tuple(a)
    if next(x for x in a if x) > 0:
        scale = -scale
    return tuple(x//scale for x in a)


@lru_cache(None)
def flats(n):
    """Signed affine flats, up to global sign, by enumerating subspaces."""
    size = 1 << n
    spaces = {(0,): (0,)}
    for v in range(1, size):
        for key, order in list(spaces.items()):
            if v not in key:
                new = order + tuple(x ^ v for x in order)
                spaces.setdefault(tuple(sorted(new)), new)
    out = set()
    for order in spaces.values():
        length = len(order)
        terms = [m for m in range(1, length) if m.bit_count() <= 2]
        shifts = {min(x ^ y for y in order) for x in range(size)}
        for mask in range(1 << len(terms)):
            sign = [(-1)**sum((x & m) == m and (mask >> i & 1)
                              for i, m in enumerate(terms))
                    for x in range(length)]
            for v in shifts:
                row = [0]*size
                for x, y in enumerate(order):
                    row[y ^ v] = sign[x]
                out.add(canonical(row))
    return tuple(sorted(out))


def sections():
    # Test all partial Walsh projections through four bits, including
    # entangled phases and non-coordinate support equations.
    count = 0
    for n in range(1, 5):
        for d in range(1, min(n, 2)+1):
            small = set(flats(n-d))
            for row in flats(n):
                slices = [tuple(sum(row[(y << d)+z]*(-1)**((a & z).bit_count())
                                    for z in range(1 << d))
                                for y in range(1 << (n-d)))
                          for a in range(1 << d)]
                live = [v for v in slices if any(v)]
                assert len(live) in (1, 2, 4)
                for v in live:
                    assert canonical(v) in small
                    assert dot(v, v)*len(live) == (1 << d)*dot(row, row)
                count += 1
    print("Partial Walsh projections:", count)


def attach(row, width, shift, pair):
    # Set the pair at shift equal to pair, fill the other bits from row.
    out = [0]*width
    for x, value in enumerate(row):
        lo = x & ((1 << shift)-1)
        out[lo | (pair << shift) | ((x-lo) << 2)] = value
    return tuple(out)


def fraction_free(v):
    k = lcm(*(x.denominator for x in v))
    return [int(x*k) for x in v], k


def scorer(cols, size):
    """Exact Gram-Schmidt with integer inner products in the candidate loop."""
    orth = []
    for a in cols:
        v = list(a)
        for z in orth:
            c, d = dot(v, z), dot(z, z)
            v = canonical([x*d-y*c for x, y in zip(v, z)])
        assert any(v)
        orth.append(v)
    weights = [F(sum(z), dot(z, z)) for z in orth]
    r = [1-sum(w*z[i] for w, z in zip(weights, orth)) for i in range(size)]
    u = dot(r, r)
    assert u == sum(r)
    rr, scale = fraction_free(r)
    norms = [dot(z, z) for z in orth]
    factor = lcm(*norms)
    # Independent least-squares cross-check at the current state.
    fit = linear([[dot(x, y) for y in cols]+[sum(x)] for x in cols])
    assert size-sum(c*sum(x) for c, x in zip(fit, cols)) == u

    def drop(a):
        num = dot(a, rr)
        if not num:
            return F(0)
        den = factor*dot(a, a)-sum(dot(a, z)**2*(factor//d)
                                   for z, d in zip(orth, norms))
        return F(num*num*factor, scale*scale*den)

    return F(u, size), drop


def greedy_path(k):
    # k independent top pairs, then the four checks on the last pair.
    n = 2*k+2
    size = 1 << n
    checks = [(2*i, 0) for i in reversed(range(1, k+1))]
    checks += [(0, b) for b in range(4)]
    candidates = sorted({attach(x, size, j, b) for j, b in checks
                         for x in flats(n-2)})
    prefix = []
    for step in range(k+1):
        rho, drop = scorer(prefix, size)
        assert rho == F(3, step+3)
        best = max(candidates, key=drop)  # first in lexicographic tie
        j, b = checks[step]
        assert best == tuple(-int((x >> j & 3) == b) for x in range(size))
        assert drop(best)/(rho*size) == F(1, step+4)
        prefix.append(best)
    assert scorer(prefix, size)[0] == F(3, k+4)
    print("Greedy prefix on", n, "bits:", len(candidates), "columns up to sign")


def all_pair_ties():
    # Prescribe the next fresh name at each stage but allow every phase
    # and support, looking at all ties achieving the comparison score.
    states = [((), {(1,)})]
    for k in range(3):
        size = 4**(k+1)
        new = []
        for state, nodes in states:
            old = [tuple(x for x in col for _ in range(4)) for col in state]
            rho, drop = scorer(old, size)
            goal = rho*size/(k+4)
            parents = set()
            for f in flats(2*k):
                atom = attach(f, size, 0, 0)
                gain = drop(atom)
                assert gain <= goal
                if gain == goal:
                    # F must lie in the augmented old span.
                    augmented = old + [(1,)*size]
                    lifted = tuple(x for x in f for _ in range(4))
                    g = [[dot(a, b) for b in augmented]+[dot(a, lifted)]
                         for a in augmented]
                    fit = linear(g)
                    assert sum(c*dot(a, lifted) for a, c in zip(augmented, fit)) == dot(lifted, lifted)
                    assert abs(f[-1]) == 1
                    parent = tuple(f[-1]*z for z in f)
                    parents.add(parent)
                    next_nodes = {tuple(z for z in v for _ in range(4)) for v in nodes}
                    child = tuple(y*(-1 if t == 0 else 1) for y in parent for t in range(4))
                    new.append((tuple(old+[atom]), next_nodes | {child}))
            assert parents == nodes
        states = new
        print("All fixed-order equality histories through", k+1, "pairs:", len(states))


def private_history():
    # Exact greedy on the private-point system with two 3-bit odd lists.
    def odd(z):
        u, v = z & 1, (z >> 1) & 1
        return (u, v, 1 ^ u ^ v)

    columns = set()
    for i in range(3):
        for j in range(3):
            points = [x for x in range(16) if odd(x)[i] and odd(x >> 2)[j]]
            assert len(points) == 4 and any(sum(odd(x)) == sum(odd(x >> 2)) == 1
                                            for x in points)
            for signs in flats(2):
                v = [0]*16
                for x, z in zip(points, signs):
                    v[x] = z
                columns.add(tuple(v))
    columns = sorted(columns)
    prefix, differences = [], []
    prev = None
    for i in range(9):
        rho, drop = scorer(prefix, 16)
        assert 16*rho >= 9-i
        weights = linear([[dot(x, y) for y in prefix]+[sum(x)] for x in prefix])
        r = [1-sum(a*y[t] for a, y in zip(weights, prefix)) for t in range(16)]
        if prev is not None:
            q = [x-y for x, y in zip(prev, r)]
            assert dot(q, q) == old_drop
            assert all(dot(q, z) == 0 for z in differences)
            differences.append(q)
        prev = r
        best = max(columns, key=drop)
        old_drop = drop(best)
        assert old_drop > 0
        prefix.append(best)
    assert len(differences) == 8
    print("Private points and 8 orthogonal greedy updates passed")


if __name__ == "__main__":
    private_history()
    sections()
    all_pair_ties()
    for k in range(3):
        greedy_path(k)
