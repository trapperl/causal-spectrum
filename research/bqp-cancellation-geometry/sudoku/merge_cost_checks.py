"""Finite checks for the one-basis lower bounds in merge_cost.md."""
from itertools import combinations
from math import isqrt

from predictive_compiler import _rank
from .overlap_accuracy import _modulus, _times
from .quadratic_basis import polar


def masks(h):
    f = _modulus(h)
    return [x | (_times(x, _times(x, x, f), f) << h)
            for x in range(1 << h)]


def sign(q, y):
    return (-1)**sum((m & y) == m for m in q)


def walsh_int(values):
    a = list(values)
    step = 1
    while step < len(a):
        for start in range(0, len(a), 2*step):
            for i in range(start, start+step):
                a[i], a[i+step] = a[i]+a[i+step], a[i]-a[i+step]
        step *= 2
    return a


def example(h):
    u = 1 << h
    s = masks(h)
    assert len({x ^ y for x, y in combinations(s, 2)}) == u*(u-1)//2
    v = walsh_int([int(x in s) for x in range(u*u)])
    q = frozenset((1 << i) | (1 << (i+h)) for i in range(h))
    w = [a*sign(q, x) for x, a in enumerate(v)]
    if sum(a*b for a, b in zip(v, w)) < 0:
        w = [-b for b in w]
    return q, v, w


def check_all(h):
    n = 2*h
    u = 1 << h
    size = u*u
    q, v, w = example(h)
    edges = [(1 << i) | (1 << j) for i, j in combinations(range(n), 2)]
    best = size
    for m in range(1 << len(edges)):
        r = frozenset(e for j, e in enumerate(edges) if m >> j & 1)
        signs = [sign(r, x) for x in range(size)]
        a, b = [walsh_int(z*t for z, t in zip(block, signs)) for block in (v, w)]
        far = 0
        for diff, transformed in ((r, a), (q ^ r, b)):
            rank = _rank(polar(diff, 1 << i) for i in range(n))
            assert sum(c*c for c in transformed) == u*size**2
            if rank >= h:
                far += 1
                assert sum(c**4 for c in transformed) <= 7*size**4
        assert far
        energies = sorted(((x+y)**2 for x, y in zip(a, b)), reverse=True)
        total = sum(energies)
        assert total >= 2*u*size**2
        used = 0
        for count, e in enumerate(energies, start=1):
            used += e
            if 8*used >= 7*total:
                assert 1792*count > size
                best = min(best, count)
                break
    print("dimension", n, "bases", 1 << len(edges), "minimum retained", best)


def large_case(h):
    q, v, w = example(h)
    u = 1 << h
    assert isqrt(len(v)) == u
    for block in (w, [a*sign(q, x) for x, a in enumerate(v)]):
        assert sum(c**4 for c in walsh_int(block)) <= 7*(u*u)**4
    print("dimension", 2*h, "two endpoint fourth moments passed")


if __name__ == "__main__":
    for h in (1, 2, 3):
        check_all(h)
    for h in (4, 6, 8):
        large_case(h)
