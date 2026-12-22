"""Run python -B -m sudoku.rank_bridge_checks from bqp-cancellation-geometry."""
from fractions import Fraction
from itertools import product
from random import Random
from sys import argv

from predictive_compiler import ONE, ZERO, _product
from .rank_bridge import (_system, add_known_zero, add_known_zero_factored,
                          certify, compiler_count)


def variable(i):
    return frozenset([1 << i])


def evaluate(p, x):
    return sum(x & t == t for t in p) % 2


def scramble(n, rng):
    coords = [variable(i) for i in range(n)]
    for _ in range(5*n):
        i, j = rng.sample(range(n), 2)
        coords[i] ^= coords[j]
    rng.shuffle(coords)
    return [q ^ rng.choice((ZERO, ONE)) for q in coords]


def query_family(secret, beta, rng):
    k = len(secret)
    n = 6*k-1
    inputs = [ZERO] + scramble(n, rng)
    inputs[0] = ONE if beta else ZERO
    for j, (_, mask) in enumerate(secret):
        if j:
            inputs[0] ^= inputs[6*j]
        for i in range(3):
            if mask >> i & 1:
                inputs[0] ^= inputs[6*j+3+i]
    checks = []
    for j, (slot, _) in enumerate(secret):
        u, z, w, a, b, c = inputs[6*j:6*j+6]
        block = [_product(z, w), _product(z, ONE ^ w)]
        block.insert(slot, _product(ONE ^ z, u))
        checks.extend(block + [_product(a, ONE ^ b), _product(b, ONE ^ c),
                               _product(c, ONE ^ a), _product(a, b)])
    rng.shuffle(checks)
    return n, checks


def check_compiler():
    rng = Random(10573)
    secrets = [[s] for s in product(range(3), range(1, 8))]
    for k in ((2, 4, 8, 16, 32) if "--large" in argv else (2, 4, 8)):
        secrets.append([(rng.randrange(3), rng.randrange(1, 8)) for _ in range(k)])
    for secret in secrets:
        for beta in (0, 1):
            n, checks = query_family(secret, beta, rng)
            count = compiler_count(n, checks)
            assert count == (0 if beta else 1 << len(secret))
    print("Scrambled compiler tests:", 2*len(secrets), "through", n, "bits")


def check_forms():
    rng = Random(8802)
    for trial in range(120):
        n = trial % 6
        masks = [i for i in range(1 << n) if i.bit_count() <= 2]

        def random_poly():
            return frozenset(t for t in masks if rng.randrange(2))

        checks = [random_poly() for _ in range(rng.randrange(6))]
        phases = [ZERO, random_poly(), random_poly()]
        extra = [(i, random_poly(), frozenset(frozenset(t for t in random_poly()
                  if t.bit_count() <= 1) for _ in range(2))) for i in range(len(checks))]
        features = [(g, q, frozenset()) for g, q in product(checks, phases)]
        features += [(checks[i], q, s) for i, q, s in extra]
        exact = {x for x in range(1 << n) if not any(evaluate(g, x) for g in checks)}
        count = compiler_count(n, checks)
        assert count is None or count == len(exact)
        for weighted in (False, True):
            mass = 0
            b = [0]*len(features)
            gram = [[0]*len(features) for _ in features]
            for x in range(1 << n):
                w = sum(evaluate(g, x) for g in checks)-1 if weighted else 1
                phi = [evaluate(g, x)*(-1)**evaluate(q, x) * all(not evaluate(p, x) for p in s)
                       for g, q, s in features]
                mass += w
                for i, v in enumerate(phi):
                    b[i] += w*v
                    for j, u in enumerate(phi):
                        gram[i][j] += w*v*u
            assert _system((1 << n)-1, checks, features, weighted) == (mass, b, gram)
        result = certify(n, checks, phases, supported=extra)
        assert result.lower <= len(exact) <= result.upper
        if result.lower > 0:
            assert result.witness in exact
        else:
            assert result.witness is None
    print("Direct comparisons on 120 systems, both forms, counts and witnesses passed")


def cycles(n):
    edges = [(i, (i+step) % n) for step in (1, 2) for i in range(n)]
    return ([_product(variable(i), ONE ^ variable(j)) for i, j in edges]
            + [_product(variable(i), variable(i+3)) for i in (0, 1)])


def check_examples():
    x, y = variable(0), variable(1)
    no = certify(2, [_product(ONE ^ x, ONE ^ y), x ^ y, x])
    assert no.upper == Fraction(1, 3) and no.verdict == "UNSAT"
    pairs = [frozenset([3 << (2*i)]) for i in range(8)]
    yes = certify(6, pairs[:3])
    assert (yes.lower, yes.upper) == (Fraction(80, 3), 32)
    assert yes.verdict == "SAT"
    assert certify(16, pairs).verdict == "unknown"
    for n in (7, 9, 11):
        checks = cycles(n)
        assert compiler_count(n, checks) is None
        assert min(sum(evaluate(g, x) for g in checks) for x in range(1, 1 << n)) >= 2
        assert certify(n, checks).verdict == "unknown"
        terms = list(cycle_cover(n))
        assert len(terms) == n+3
        for x in range(1 << n):
            hits = [i for i, _, s in terms if all(not evaluate(p, x) for p in s)]
            assert len(hits) == int(x != 0)
            assert all(evaluate(checks[i], x) for i in hits)
        fitted = certify(n, checks, phases=(), supported=terms)
        assert (fitted.lower, fitted.upper, fitted.witness) == (1, 1, 0)
    print("Strict YES and NO, abstention, and cycle covers passed")


def cycle_cover(n):
    # x_0=0 and last one at i. Its successor is zero.
    for i in range(1, n):
        yield i, ZERO, [variable(0), ONE ^ variable(i), *map(variable, range(i+1, n))]
    # x_0=1 and first zero among x_1, x_2, x_3 at j.
    for j in range(1, 4):
        yield j-1, ZERO, [variable(j)] + [ONE ^ variable(i) for i in range(j)]
    # Otherwise x_0 x_3 fails.
    yield 2*n, ZERO, [ONE ^ variable(i) for i in range(4)]


def check_selector():
    # All 16 possible failure sets on two bits, using four point indicators.
    points = [(variable(0) ^ a, variable(1) ^ b) for a, b in product((ZERO, ONE), repeat=2)]
    for subset in range(16):
        factors = [pair for i, pair in enumerate(points) if subset >> i & 1]
        checks = [_product(a, b) for a, b in factors]
        expected = {0} | {4+x for x in range(4) if not any(evaluate(g, x) for g in checks)}
        for lifted in (add_known_zero(2, checks), add_known_zero_factored(2, factors)):
            values = [sum(evaluate(g, x) for g in lifted) for x in range(8)]
            assert {x for x, v in enumerate(values) if v == 0} == expected
            assert 1 not in values
            # Deliberately exhaustive, only to check the reduction on tiny inputs.
            extra = []
            restricted = []
            for x, v in enumerate(values):
                if v:
                    index = next(i for i, g in enumerate(lifted) if evaluate(g, x))
                    s = [variable(j) ^ (ONE if x >> j & 1 else ZERO) for j in range(3)]
                    extra.append((index, ZERO, s))
                    if x & 4:
                        restricted.append((index, ZERO, s[:2]))
            fit = certify(3, lifted, phases=(), supported=extra)
            upper = certify(2, checks, phases=(), supported=restricted).upper
            assert fit.lower == len(expected)
            assert (upper < 1) == (len(expected) == 1)
    print("Both selector lifts passed for all 16 two-bit failure sets")


if __name__ == "__main__":
    check_selector()
    check_forms()
    check_examples()
    check_compiler()
