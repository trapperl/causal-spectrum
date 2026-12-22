"""Run python -B -m sudoku.overlap_accuracy_checks from the research parent."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import prod
from random import Random

from predictive_compiler import ONE, ZERO, _product
from .overlap_accuracy import _modulus, _times, masks, pair_list, prefix_weights
from .overlap_correction import upper_list
from .rational_transfer import upper


def sign(a):
    return (-1)**(a.bit_count() & 1)


def eval_poly(p, word):
    return sum(word & t == t for t in p) % 2


def variable(i):
    return frozenset([1 << i])


def test_fields():
    for d in range(1, 7):
        q = 1 << d
        polynomial = _modulus(d)
        for x in range(1, q):
            assert len({_times(x, y, polynomial) for y in range(q)}) == q
    cases = 0
    for d, m in [(2, 3), (3, 6), (4, 7), (5, 8)]:
        q = 1 << d
        distribution = Counter(masks(m, d))
        assert sum(distribution.values()) == q*q
        modulus = _modulus(d)
        for y in range(1 << m):
            s = sum(sign(y & a)*count for a, count in distribution.items())
            roots = 0
            for a in range(q):
                v = 0
                for i in reversed(range(m)):
                    v = _times(v, a, modulus) ^ ((y >> i) & 1)
                roots += v == 0
            assert s == roots*q
            assert not y or 0 <= s <= (m-1)*q
            cases += 1
    print("Field and exact root counts passed on", cases, "patterns")


def test_prefixes():
    # For 16 checks the two mask counts tie. At 17 the field wins.
    for m in range(1, 8):
        weights = prefix_weights(m, 2)
        for y in range(1, 1 << m):
            total = sum(c*sign(y & p) for (j, p), c in weights.items() if y >> j & 1)
            assert total == 1
    weights = prefix_weights(17, 1)
    errors = []
    for y in [1, 3, 0x1ffff, 0x15555, 0xa60e]:
        total = sum(c*sign(y & p) for (j, p), c in weights.items() if y >> j & 1)
        error = (y.bit_count()-1)*(1-total)
        assert 0 <= error <= 1
        errors.append(error)
    assert any(errors)
    print("Full-mask and field branches passed. Sample nonzero error:", max(errors))


def hidden(k):
    # Three failures per block. The XOR of the u bits is one.
    free = [variable(i) for i in range(k-1)]
    u = [ONE ^ frozenset(1 << i for i in range(k-1))] + free
    factors, exact = [], []
    prefix = ZERO
    for j in range(k):
        z, w = variable(k-1+j), variable(2*k-1+j)
        factors.extend([(ONE ^ z, u[j]), (z, w), (z, ONE ^ w)])
        exact.append((3*j, prefix, frozenset()))
        for i in (1, 2):
            exact.append((3*j+i, prefix, frozenset([u[j] ^ ONE])))
        prefix ^= u[j]
    return 3*k-1, factors, exact


def test_hidden():
    for k in range(1, 6):
        n, factors, exact = hidden(k)
        checks = [_product(a, b) for a, b in factors]
        assert upper((1 << n)-1, checks, exact) == 0
        observed = Counter()
        for x in range(1 << n):
            pattern = sum(eval_poly(g, x) << j for j, g in enumerate(checks))
            assert pattern
            observed[pattern] += 1
        for digits in product((0, 1, 2, 4), repeat=k):
            y = sum(t << (3*j) for j, t in enumerate(digits))
            # Each visible pattern occurs 2^k times before conditioning.
            if any(t in (2, 4) for t in digits):
                assert observed[y] == 1 << (k-1)
            else:
                assert observed[y] == (1 << k)*(sum(digits) % 2)
        if k == 2:
            correction = list(pair_list(n, checks, 2))
            assert upper((1 << n)-1, checks, upper_list(factors, correction)) == 0
    print("Hidden-bit distributions and matching raw-input fits through five blocks passed")


def test_interpolation():
    for d in range(2, 13):
        nodes = [F(1, 2)+F(j, 4*(d-1)) for j in range(d)]
        # Partial fractions of 1-B(0)B(z).
        c = [-prod(nodes)*(t-1/t)*prod((u-1/t)/(1-u/t) for u in nodes if t != u)
             for t in nodes]
        assert sum(map(abs, c)) <= 24**(d-1)
        for j in range(3*d+1):
            assert abs(int(j == 0)-sum(a*t**j for a, t in zip(c, nodes))) <= prod(nodes)
    print("Rational interpolation coefficients passed through 12 nodes")


def test_gram():
    rng = Random(821)
    for n in range(1, 8):
        for _ in range(7):
            size = rng.randint(1, min(12, 1 << n))
            indices = rng.sample(range(1 << n), size)
            coeff = [rng.randint(-3, 3) for i in indices]
            def value(x):
                return sum(a*sign(i & x) for i, a in zip(indices, coeff))
            def h(t):
                return sum(a*b*(-t)**(i ^ j).bit_count()
                           for i, a in zip(indices, coeff) for j, b in zip(indices, coeff))
            actual = sum(3**x.bit_count()*value(x)**2 for x in range(1 << n))
            assert F(actual, 4**n) == h(F(1, 2))
            assert h(F(3, 4)) <= size*h(F(1, 2))
            assert max(value(x)**2 for x in range(1 << n)) <= (2*size)**14*h(F(1, 2))
    print("All 49 biased-cube Gram comparisons passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    test_fields()
    test_prefixes()
    test_hidden()
    test_interpolation()
    test_gram()
