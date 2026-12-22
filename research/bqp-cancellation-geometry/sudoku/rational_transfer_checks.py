"""Finite tests for rational_transfer.md. Standard library only."""
from fractions import Fraction
from itertools import combinations, product
from random import Random

from predictive_compiler import ONE, ZERO, _product
from .rank_bridge import (add_known_zero, add_known_zero_factored, certify)
from .rational_transfer import (selector_upper, shrink, unique_zero_lower, upper)


def evaluate(p, x):
    return sum(x & t == t for t in p) % 2


def exhaustive(n, checks):
    """Tiny test oracle only. Deliberately enumerate all words."""
    terms = []
    for x in range(1 << n):
        i = next(j for j, g in enumerate(checks) if evaluate(g, x))
        s = [frozenset([1 << j]) ^ (ONE if x >> j & 1 else ZERO) for j in range(n)]
        terms.append((i, ZERO, s))
    return terms


def test_transfers():
    # Test padding with a strictly inexact certificate on one half.
    x, y, t = (frozenset([1 << j]) for j in range(3))
    checks = (_product(ONE ^ x, ONE ^ y), x ^ y, x)
    terms = [(i, ZERO, frozenset([t])) for i in range(3)]
    terms += [(i, ZERO, frozenset([ONE ^ t, *s])) for i, _, s in exhaustive(2, checks)]
    assert upper(7, checks, terms) == Fraction(1, 3)
    assert upper(3, checks, shrink(2, checks, 1, terms)) == 0
    # Both selector layouts, and both directions. Use only relevant bits in
    # the test oracle, so free bits have their full multiplicity in the score.
    def tiny_oracle(width, polynomials):
        relevant = max((m.bit_length() for p in polynomials for m in p), default=0)
        assert relevant <= width
        return exhaustive(relevant, polynomials)

    factors = [(x ^ a, y ^ b) for a, b in product((ZERO, ONE), repeat=2)]
    rng = Random(20261214)
    for trial in range(12):
        rng.shuffle(factors)
        original = [_product(a, b) for a, b in factors]
        for factored in (False, True):
            padded = (add_known_zero_factored(2, factors) if factored
                      else add_known_zero(2, original))
            fit = unique_zero_lower(3, padded, tiny_oracle)
            verdict = certify(3, padded, phases=(), supported=fit)
            assert verdict.lower == 1 and verdict.witness == 0
            reduced = selector_upper(2, len(original), fit, factored=factored)
            assert upper(3, original, reduced) == 0
    assert unique_zero_lower(0, [], tiny_oracle) == []
    print("Both selector layouts, 24 round trips and strict error reduction passed")


def and_checks():
    # Low bits u, v, z. Each of the six lines on the four bad vertices
    # is a product of two affine bits in the original three variables.
    bad = [x for x in range(8) if (x & 1)*(x >> 1 & 1) != x >> 2]
    checks = []
    for a, b in combinations(bad, 2):
        masks = [m for m in range(1, 8) if ((a ^ b) & m).bit_count() % 2 == 0]
        factors = []
        for m in masks[:2]:
            p = frozenset(1 << j for j in range(3) if m >> j & 1)
            factors.append(p if evaluate(p, a) else ONE ^ p)
        g = _product(*factors)
        assert [x for x in range(8) if evaluate(g, x)] == [a, b]
        checks.append(g)
    return checks


def test_and():
    # All affine subspaces in one three-bit block. Closing the direction
    # space under XOR and translating generates every affine flat.
    flats = set()
    for basis in product(range(8), repeat=3):
        space = {0}
        for v in basis:
            space |= {x ^ v for x in space}
        for x in range(8):
            flats.add(frozenset(y ^ x for y in space))
    graph = {0, 1, 2, 7}
    assert len(flats) == 51
    assert [max(len(flat & graph) for flat in flats if len(flat) == 1 << d)
            for d in range(4)] == [1, 2, 3, 4]
    checks = and_checks()
    for x in range(8):
        correct = (x & 1)*(x >> 1 & 1) == x >> 2
        assert sum(evaluate(g, x) for g in checks) == (0 if correct else 3)
    # Each failure has weight 1/3 on one block. Tensor inclusion-exclusion
    # provides a direct (exponential) exact reference on small products.
    for k in range(1, 5):
        for x in range(1 << (3*k)):
            counts = [sum(evaluate(g, (x >> (3*j)) & 7) for g in checks)
                      for j in range(k)]
            r = Fraction(1)
            for count in counts:
                r *= 1 - Fraction(count, 3)
            assert r == int(sum(counts) == 0)
    assert certify(3, checks).lower == 4
    print("All six lines, the gate fit and 4,680 product assignments passed")


def test_conversion():
    # Complex phases are powers of exp(i*pi/4), stored exactly modulo 8.
    total = 0
    for k in range(1, 6):
        for outcomes in range(1 << k):
            outputs = set()
            for word in range(1 << (2*k+1)):
                p = word & 1
                phase = p
                output = []
                for j in range(k):
                    u, v = (word >> (2*j+1)) & 1, (word >> (2*j+2)) & 1
                    z = u*v
                    a = p ^ u ^ v
                    b, c = a ^ u, a ^ v
                    assert a+b+c == p + 2*(a ^ z)
                    phase += 2*(a ^ z)
                    s = (outcomes >> j) & 1
                    phase += 4*s*z + 4*s*((a ^ b)*(a ^ c))
                    output.extend([b, c])
                    p = a
                output.append(p)
                assert phase % 8 == sum(output) % 8
                outputs.add(tuple(output))
                total += 1
            assert len(outputs) == 1 << (2*k+1)
    print("All corrected phase paths through five blocks:", total)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    test_transfers()
    test_and()
    test_conversion()
