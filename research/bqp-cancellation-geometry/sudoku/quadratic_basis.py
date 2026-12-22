"""Common Walsh change of basis for failure-labelled quadratic certificates.

Use rank_bridge's binary polynomials. A weighted term is (weight, check
index, phase, support equations). The dictionary of factors supplies pairs
of affine polynomials. The transformed term (weight, index, phase) denotes
a pure sign followed by the check's four-shift projection.
"""
from fractions import Fraction as F
from itertools import combinations

from bqp_experiment_v5 import bitlist, substitute
from predictive_compiler import ONE, ZERO, _product, _rank


def affine_rows(equations):
    """Return pivot bits and replacements, or None for an empty flat."""
    pivots = {}
    for e in equations:
        for bit, p in pivots.items():
            if bit in e:
                e = e ^ {bit} ^ p
        if not e:
            continue
        if e == ONE:
            return None
        bit = max(e)
        pivots[bit] = e ^ {bit}
    return pivots


def kernel(n, rows):
    pivots = affine_rows(frozenset(bitlist(row)) for row in rows)
    for bit in bitlist(((1 << n)-1) ^ sum(pivots)):
        v = bit
        for key, p in reversed(list(pivots.items())):
            if (sum(p) & v).bit_count() % 2:
                v |= key
        yield v


def polar(q, v):
    out = 0
    for m in q:
        if m.bit_count() == 2:
            for bit in bitlist(m & v):
                out ^= m ^ bit
    return out


def expected_kernel(n, rows, q, i, neighbors):
    """Exact E |radical|. Unexposed edges are the clique above i and
    the star from i to neighbors (a subset of that clique).
    """
    rows = tuple(rows)
    bit = 1 << i
    tail = ((1 << n)-1) ^ ((bit << 1)-1)
    assert not (neighbors & ~tail)

    def part(s, zero, nonzero=0):
        # v in D, v_zero=0, v_nonzero != 0 if this filter is given.
        # The random image is supported on s and annihilates v.
        krows = rows + tuple(bitlist(s))
        equations = rows + tuple(bitlist(zero)) + tuple(
            polar(q, u) for u in kernel(n, krows))
        count = 1 << (n - _rank(equations))
        if nonzero:
            count -= 1 << (n - _rank(equations + tuple(bitlist(nonzero))))
        if not count:
            return F(0)
        rank = _rank(krows) - _rank(rows) - int(bool(nonzero & s))
        return F(count, 1 << rank)

    return (part(tail | bit, 0, neighbors) if neighbors else F(0)) + (
        part(tail, neighbors, tail) if tail else F(0)) + (
        part(neighbors, tail, bit) + part(0, tail | bit))


def choose_twist(n, flats):
    """Deterministic conditional expectations. n is even.
    flats lists (direction equations as integer masks, phase).
    """
    if n % 2:
        raise ValueError("extend odd dimension first")
    flats = list(flats)
    entries = [(1, tuple(rows), q) for rows, q in flats]
    entries.append((3*max(1, len(flats)), (), ZERO))
    twist = ZERO
    for i, j in combinations(range(n), 2):
        edge = (1 << i) | (1 << j)
        neighbors = ((1 << n)-1) ^ ((2 << j)-1)

        def cost(t):
            return sum(w * expected_kernel(n, rows, q ^ t, i, neighbors)
                       for w, rows, q in entries)

        if cost(twist ^ {edge}) < cost(twist):
            twist ^= {edge}
    return twist


def walsh(n, q, equations=()):
    """Orthogonal Walsh transform of a signed flat on even n.
    Output (scalar, sign polynomial, independent affine equations), or None.
    """
    if n % 2:
        raise ValueError("Walsh normalization here requires even n")
    pivots = affine_rows(equations)
    if pivots is None:
        return None
    live = (1 << n)-1
    q ^= frozenset(bit | (bit << n) for bit in bitlist(live))
    for bit, p in pivots.items():
        live ^= bit
        q = substitute(q, bit, p)
    exponent = -n//2
    while True:
        pair = next((m for m in sorted(q) if (m & live).bit_count() == 2), None)
        if pair is None:
            break
        a, b = bitlist(pair)
        u = frozenset(m ^ a for m in q if m & a and m != pair)
        v = frozenset(m ^ b for m in q if m & b and m != pair)
        q = frozenset(m for m in q if not m & pair) ^ _product(u, v)
        live ^= pair
        exponent += 1
    eq = affine_rows(frozenset((m ^ a) >> n for m in q if m & a)
                     for a in bitlist(live))
    if eq is None:
        return None
    phase = frozenset(m >> n for m in q if not m & live)
    return (F(2)**(exponent + live.bit_count()), phase,
            tuple(p ^ {key} for key, p in eq.items()))


def compile_terms(n, factors, terms):
    """Return common twist, target (including its sign), projected terms."""
    dim = n + n % 2
    active = []
    for a, i, q, support in terms:
        u, v = factors[i]
        eq = tuple(support) + (u ^ ONE, v ^ ONE)
        if a and affine_rows(eq) is not None:
            active.append((F(a), i, q, eq))
    t = choose_twist(dim, [(tuple(map(sum, eq)), q) for a, i, q, eq in active])
    scalar, target, eq = walsh(dim, t)
    assert scalar == 1 and not eq
    out = []
    for a, i, q, support in active:
        c, phase, eq = walsh(dim, t ^ q, support)
        for mask in range(1 << len(eq)):
            p = phase
            for j, e in enumerate(eq):
                if mask >> j & 1:
                    p ^= e
            out.append((a*c / (1 << len(eq)), i, p))
    assert len(out) <= 9*len(active)
    return t, target, out


def recover(dim, twist, projected):
    """Return primal terms on the even-dimensional cube, before slicing."""
    for a, i, q in projected:
        c, p, eq = walsh(dim, q)
        yield F(a)*c, i, p ^ twist, eq


def merge_centers(n, p, q, left, right, groups):
    """Return a balanced intermediate polar form for a close pair."""
    edges = frozenset(m for m in p ^ q if m.bit_count() == 2)
    d = _rank(polar(edges, 1 << i) for i in range(n))
    if (1 << d) > 4*groups**2*left*right:
        return None
    center = p
    for k in range(0, d+1, 2):
        if (left << k) >= right << (d-k) or k == d:
            break
        a, b = bitlist(min(edges))
        u, v = (frozenset(bitlist(polar(edges, z))) for z in (a, b))
        delta = frozenset(m for m in _product(u, v) if m.bit_count() == 2)
        edges ^= delta
        center ^= delta
    return center
