"""Finite independent tests of the common quadratic basis proof."""
from fractions import Fraction as F
from itertools import combinations, product
from random import Random

from predictive_compiler import ONE, ZERO, _product, _rank
from .quadratic_basis import (compile_terms, expected_kernel, merge_centers,
                              polar, recover, walsh)

rng = Random(73109)


def value(p, x):
    return sum(x & m == m for m in p) % 2


def sign(p, x):
    return 1-2*value(p, x)


def inside(eq, x):
    return all(not value(p, x) for p in eq)


def poly(n, degree):
    return frozenset(m for m in range(1 << n)
                     if m.bit_count() <= degree and rng.randrange(2))


def rank(n, p):
    return _rank(polar(p, 1 << j) for j in range(n))


def kernels():
    cases = 0
    for n in range(1, 6):
        for i in range(n):
            for j in range(i, n):
                neighbors = ((1 << n)-1) ^ ((2 << j)-1)
                pending = [(1 << a) | (1 << b)
                           for a, b in combinations(range(n), 2)
                           if (a, b) > (i, j)]
                for z in range(8):
                    rows = [rng.randrange(1 << n) for _ in range(z % (n+1))]
                    q = poly(n, 2)
                    space = [x for x in range(1 << n) if all(
                        (r & x).bit_count() % 2 == 0 for r in rows)]
                    count = 0
                    for choice in product((0, 1), repeat=len(pending)):
                        r = q ^ {e for e, b in zip(pending, choice) if b}
                        count += sum(all((polar(r, x) & y).bit_count() % 2 == 0
                                         for y in space) for x in space)
                    assert expected_kernel(n, rows, q, i, neighbors) == F(
                        count, 1 << len(pending))
                    cases += 1
    return cases


def projection(factors, i, p, y):
    u, v = factors[i]
    a, b = sum(u), sum(v)
    return F(sign(p, y) - sign(u, 0)*sign(p, y ^ a)
             - sign(v, 0)*sign(p, y ^ b)
             + sign(u ^ v, 0)*sign(p, y ^ a ^ b), 4)


def primal(terms, failures, x):
    return sum(a*sign(q, x) for a, i, q, eq in terms
               if inside(eq, x) and value(failures[i], x))


def transforms():
    cases = 0
    for n in range(7):
        dim = n + n % 2
        words = range(1 << dim)
        for _ in range(12):
            factors = [(ONE, ONE), (ZERO, ONE)]
            factors.extend((poly(n, 1), poly(n, 1)) for _ in range(5))
            failures = [_product(*pair) for pair in factors]
            terms = [(F(rng.randrange(-8, 9), 7), i, poly(n, 2),
                      tuple(poly(n, 1) for _ in range(rng.randrange(4))))
                     for i in range(len(factors))]
            t, target, out = compile_terms(n, factors, terms)
            assert rank(dim, t) == rank(dim, target) == dim
            restored = list(recover(dim, t, out))
            xs = [primal(terms, failures, x) for x in words]
            assert xs == [primal(restored, failures, x) for x in words]
            error = 0
            for y in words:
                diff = sign(target, y) - sum(
                    a*projection(factors, i, p, y) for a, i, p in out)
                assert diff == sum((1-xs[x])*sign(t, x)*(-1)**(
                    (x & y).bit_count()) for x in words) / F(1 << (dim//2))
                error += diff**2
            assert error == (1 << (dim-n))*sum((1-x)**2 for x in xs[:1 << n])
            cases += 1
    return cases


def centers():
    count = 0
    for n in (2, 4, 8, 12, 20):
        for _ in range(80):
            def random_center():
                return frozenset((1 << a) | (1 << b)
                                 for a, b in combinations(range(n), 2)
                                 if rng.randrange(2))
            p, q = random_center(), random_center()
            b = rng.randrange(2, 11)
            u, v = (rng.randrange(1, 81) for j in range(2))
            d = rank(n, p ^ q)
            r = merge_centers(n, p, q, u, v, b)
            if (1 << d) > 4*b*b*u*v:
                assert r is None
                continue
            i, j = rank(n, p ^ r), rank(n, q ^ r)
            assert i+j == d
            assert (u << i) + (v << j) <= 10*b*u*v
            count += 1
    return count


if __name__ == "__main__":
    print("conditional kernel counts:", kernels())
    print("complete forward/inverse fits:", transforms())
    print("balanced merges:", centers())
