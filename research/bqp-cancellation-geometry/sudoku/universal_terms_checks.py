"""Recheck the universal construction with exact integers and fractions."""
from fractions import Fraction
from itertools import product
from random import Random

from predictive_compiler import ZERO, ONE, _product
from .rank_bridge import certify
from .overlap_correction import corrections, upper_list, slice_upper
from .rational_transfer import upper
from .universal_terms import CUTS, PARTS, compile_system, packed_word


def check_partition():
    union = set()
    for part, equations in zip(PARTS, CUTS):
        words = {packed_word(digits) for digits in part}
        actual = {x for x in range(256) if all(
            ((x & mask).bit_count() & 1) == value for mask, value in equations)}
        assert actual == words and len(actual) == 1 << (8-len(equations))
        assert not union & actual
        union |= actual
    expected = {packed_word(p) for p in product("012", repeat=4)}
    assert union == expected
    assert list(map(len, CUTS)) == [4]+[5]*7+[7]*4+[8]
    print("All 256 inputs, 81 passing words, 13 disjoint affine parts passed")


def check_cost():
    low, high = Fraction(15976, 10000), Fraction(15977, 10000)

    def weight(x):
        return sum(x**-len(cut) for cut in CUTS)
    assert weight(low) > 1 > weight(high)
    for n in range(8):
        assert (1 << n)+2 <= 5*low**n
    assert 13+27*(8-5)+2 <= 5*low**8
    # The leaf expression only adds 27 per extra dimension.
    assert 5*(low-1)*low**8 >= 27
    print("Exact root bracket (1.5976, 1.5977) and induction constants passed")


def variable(i):
    return frozenset([1 << i])


def value(p, x):
    return sum(x & mask == mask for mask in p) % 2


def check(n, pairs, refit=False):
    checks = [_product(a, b) for a, b in pairs]
    witness, terms = compile_system(n, pairs)
    if witness is not None:
        assert not terms and 0 <= witness < 1 << n
        assert not any(value(g, witness) for g in checks)
        return 0
    assert len(terms)+2 <= 5*Fraction(15977, 10000)**n
    # Independent pointwise test with bit-parallel truth tables. All
    # emitted terms must have unit coefficient and disjoint actual support.
    full = (1 << (1 << n))-1
    cache = {}

    def table(p):
        if p not in cache:
            cache[p] = sum(value(p, x) << x for x in range(1 << n))
        return cache[p]

    covered = 0
    for i, phase, support in terms:
        assert phase == ZERO and 0 <= i < len(checks)
        mask = table(checks[i])
        for p in support:
            assert all(t.bit_count() <= 1 for t in p)
            mask &= ~table(p)
        assert mask and not covered & mask
        covered |= mask
    assert covered == full
    if refit:
        assert certify(n, checks, phases=(), supported=terms).upper == 0
    return len(terms)


def test_inputs():
    # All products on two bits, including repeated and constant factors.
    forms = [frozenset(j for j in (0, 1, 2) if i >> j & 1) for i in range(8)]
    for pair in product(forms, repeat=2):
        check(2, [pair])
        check(2, [pair, (ONE, ONE)], refit=True)
    rng = Random(443)
    yes = no = 0
    for trial in range(150):
        n = trial % 11

        def form():
            return frozenset(t for t in [0]+[1 << j for j in range(n)]
                             if rng.getrandbits(1))

        pairs = [(form(), form()) for _ in range(rng.randrange(3*n+4))]
        if check(n, pairs, refit=n <= 4):
            no += 1
        else:
            yes += 1
    assert yes and no
    print("128 elementary inputs and 150 mixed systems passed. Mixed SAT/UNSAT:", yes, no)


def packed_tests():
    # Four fresh independent pairs force a full block. The last product
    # makes this a cover. A second block tests recursion and lifting.
    for k in (4, 8):
        pairs = [(variable(2*i), variable(2*i+1)) for i in range(k)]
        pairs.append((ONE, ONE))
        n = 2*k
        if k == 4:
            assert check(n, pairs, refit=True) == 28
        else:
            # Check on the recursive list without building huge truth tables.
            witness, terms = compile_system(n, pairs)
            assert witness is None and len(terms) == 15+13*28
            for x in Random(145).sample(range(1 << n), 128):
                assert sum(value(pairs[i][0], x)*value(pairs[i][1], x)
                           for i, _, s in terms if all(not value(p, x) for p in s)) == 1
        assert check(n, pairs[:-1]) == 0
    print("One- and two-block branches passed, including the original verifier on one block")


def lower_tests():
    for n in range(10):
        a = n//2
        left = [variable(j) for j in range(a)]
        right = [variable(j) for j in range(a, n)]
        left.append(ONE ^ frozenset(1 << j for j in range(a)))
        right.append(ONE ^ frozenset(1 << j for j in range(a, n)))
        pairs = list(product(left, right))
        checks = [_product(x, y) for x, y in pairs]
        assert len(checks) == (n+2)**2//4
        unique = set()
        for word in range(1 << n):
            hits = [i for i, g in enumerate(checks) if value(g, word)]
            assert len(hits) % 2 == 1
            if len(hits) == 1:
                unique.add(hits[0])
        assert len(unique) == len(checks)
        running, terms = ZERO, []
        for i, g in enumerate(checks):
            terms.append((i, running, ()))
            running ^= g
        assert running == ONE
        assert certify(n, checks, phases=(), supported=terms).upper == 0
    print("Lower bound and matching running signs verified for dimensions 0 through 9")


def correction_tests():
    x, y = variable(0), variable(1)
    factors = [(x ^ ONE, y ^ ONE), (x ^ y, ONE), (x, ONE)]
    base_terms = [(j, ZERO, frozenset()) for j in range(3)]
    outcomes = []
    for extra in ([], [(ZERO, ZERO)], [(x, ONE)]):
        pairs = factors + extra
        checks = [_product(*p) for p in pairs]
        assert upper(3, checks, base_terms) == Fraction(1, 3)
        correction = list(corrections(2, pairs, base_terms))
        assert len(correction) <= (len(pairs)-1)*12+len(pairs)**2
        error = Fraction(0)
        for word in range(4):
            hits = [value(g, word) for g in checks]
            predicted = Fraction(0)
            for weight, i, j, q, s in correction:
                assert i != j
                if hits[i] and hits[j] and not any(value(p, word) for p in s):
                    predicted += weight*(-1)**value(q, word)
            if sum(hits) == 1:
                assert predicted == 0
            error += (sum(hits)-1-predicted)**2
        assert error < 1
        outcomes.append(error)
        assert upper(3, checks, upper_list(pairs, correction)) < 1
    assert outcomes == [Fraction(1, 81), 0, 0]
    # The sole two-hit word is x=1, y=0. On a 9-bit lift the following
    # correction equals one there when the top padding bit is zero, and
    # zero on the opposite half. Total error 64, mean error 1/8.
    padded = [(1, 1, 2, ZERO, frozenset([variable(8)]))]
    checks = [_product(*p) for p in factors]
    assert upper(511, checks, upper_list(factors, padded)) >= 1
    assert upper(3, checks, slice_upper(2, factors, padded)) == 0
    try:
        list(corrections(2, factors[:2], base_terms[:2]))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a satisfiable input")
    print("Pair correction passed, including threshold equality and nonzero error")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check_partition()
    check_cost()
    test_inputs()
    packed_tests()
    lower_tests()
    correction_tests()
