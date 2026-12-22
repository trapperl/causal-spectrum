"""Finite tests for parity_cost.md, with exact arithmetic."""
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod
from random import Random

from predictive_compiler import ONE, ZERO
from .parity_cost import encode, certificate
from .rank_bridge import certify


def ev(p, x):
    return sum(x & m == m for m in p) & 1


def interpolation():
    for d in range(1, 41):
        a = max(1, d//5)
        nodes = [2*(j+j*j//a)-1 for j in range(1, d+1)]
        coeffs = [prod(Fraction(y, y-x) for y in nodes if y != x) for x in nodes]
        assert sum(abs(c) for c in coeffs) <= 2*d*comb(d+a, a)
        for i in range(d):
            assert sum(c*x**i for c, x in zip(coeffs, nodes)) == int(i == 0)
        tri = [3*(j+j*j//a)-2 for j in range(1, d+1)]
        c3 = [prod(Fraction(y, y-x) for y in tri if y != x) for x in tri]
        assert sum(abs(c) for c in c3) <= 2*d*comb(d+a, a)
        assert all(sum(c*x**i for c, x in zip(c3, tri)) == int(i == 0)
                   for i in range(d))
    print("Binary and ternary interpolation and norm bounds through 40 nodes passed")


def bit_parity(n):
    return n.bit_count() & 1


def cuts():
    # Compute the signed functional by direct enumeration on K4. Nodes
    # 1 and 3 reproduce every polynomial of degree at most one.
    edges = list(combinations(range(4), 2))
    stars = [sum(1 << j for j, edge in enumerate(edges) if u in edge) for u in range(4)]
    weights = {1: Fraction(3, 2), 3: Fraction(-1, 2)}
    samples = []
    for y in range(1 << len(edges)):
        defect = 1 ^ sum(bit_parity(y & s) << u for u, s in enumerate(stars))
        w = weights[defect.bit_count()] / (4*8)
        samples.append((y, defect, w))
    assert sum(w for y, defect, w in samples) == 1
    for mask in range(64):
        value = sum(w*(-1)**bit_parity(y & mask) for y, defect, w in samples)
        if not mask:
            assert value == 1
        elif mask in stars:
            assert value == (-1)**(mask == stars[0])
        if mask.bit_count() <= 1:
            for u in range(4):
                assert sum(w*((defect >> u) & 1)*(-1)**bit_parity(y & mask)
                           for y, defect, w in samples) == 0
    print("Direct signed cut and local failure tests on K4 passed")


def mask_tests():
    for b in range(2):
        fiber = [x for x in range(8) if (x.bit_count() >= 2) == b]
        assert len(fiber) == 4
        for j in range(3):
            assert {x >> j & 1 for x in fiber} == {0, 1}
        for mask in range(1, 8):
            opposite = sum(bit_parity(mask & (x ^ y)) for x, y in product(fiber, repeat=2))
            assert Fraction(opposite, 16) >= Fraction(3, 8)
    for s in range(1, 256):
        assert any(i//3 != j//3 and bit_parity(s & ((1 << i) | (1 << j)))
                   for i, j in combinations(range(9), 2))
    print("Both raw fibers and all 255 nonconstant selector masks passed")


def ternary_tests():
    # K4, three trits per star and 3^2 legal words. Normalize the two
    # nonshared trace bits by a character with label (0,1,2).
    from .factored_projection_checks import dual_rows
    for charge in range(3):
        legal = [(a, b, (charge-a-b) % 3) for a, b in product(range(3), repeat=2)]
        table = []
        for a, b, c in legal:
            labels = (a, b, c, b+2*c)
            word = sum(int((v+shift) % 3 != 0) << (2*j+shift)
                       for j, v in enumerate(labels) for shift in range(2))
            table.append(word)
        inv = dual_rows([1 | (x << 1) for x in table])
        # Along the affine section (x,0,1) per bit, every forbidden word
        # either differs on a constant coordinate or encodes an illegal
        # eight-bit word. Test all of the latter explicitly.
        for tau in set(range(256))-set(table):
            rows = [sum(((x ^ tau) & -(x ^ tau) == (1 << j)) << i
                        for i, x in enumerate(table)) for j in range(8)]
            forms = [sum(bit_parity(r & row) << j for j, r in enumerate(inv))
                     for row in rows]
            for x in range(256):
                selected = sum(bit_parity(f & (1 | x << 1)) << j
                               for j, f in enumerate(forms))
                assert bit_parity(selected)
                if x in table:
                    assert selected == (x ^ tau) & -(x ^ tau)
    print("All three charges and 741 nontrivial forbidden-word sections passed")


def compiler_tests():
    small = encode([(0, 1)], [1, 0])
    terms = certificate(small)
    assert (small.n, len(terms)) == (19, 24)
    fit = certify(small.n, small.failures, phases=(), supported=terms)
    assert fit.upper == 0 and fit.verdict == "UNSAT"
    # Complete local check of the 9-selector first-one rule.
    for y in range(512):
        if bit_parity(y):
            assert sum((y >> j & 1) and (y % (1 << j) == 0) for j in range(9)) == 1
    # Use the actual 3-regular encoding, no dense Gram matrix.
    edges = list(combinations(range(4), 2))
    instance = encode(edges, [1, 0, 0, 0])
    terms = certificate(instance)
    assert len(terms) == len(instance.failures) == 9216
    # Index the output by raw local word. Other supports automatically
    # vanish since each term requires its own exact raw word.
    tables = [{} for _ in instance.flags]
    for clause in instance.clauses:
        tables[clause.vertex][clause.word] = clause
        for j in range(9):
            i, phase, support = terms[clause.start+j]
            assert i == clause.start+j
            assert all(frozenset([1 << k]) ^ (ONE if clause.word >> l & 1 else ZERO)
                       in support for l, k in enumerate(clause.raw))
    rng = Random(50921)
    for trial in range(512):
        x = rng.getrandbits(instance.n)
        score = 0
        for v, table in enumerate(tables):
            raw = next(iter(table.values())).raw
            word = sum(((x >> k) & 1) << j for j, k in enumerate(raw))
            assert ev(instance.flags[v], x) == int(word in table)
            if word in table:
                start = table[word].start
                for i, phase, support in terms[start:start+9]:
                    if ev(instance.failures[i], x) and not any(ev(p, x) for p in support):
                        score += (-1)**ev(phase, x)
        assert score == 1
    try:
        certificate(encode(edges, [1, 1, 0, 0]))
    except ValueError:
        pass
    else:
        raise AssertionError("even charges should not trigger the construction")
    print("Exact U=0 on 19 bits, 9,216-term K4 list on 512 inputs and even-charge control passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    interpolation()
    cuts()
    mask_tests()
    ternary_tests()
    compiler_tests()
