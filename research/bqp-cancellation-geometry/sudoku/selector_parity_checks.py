"""Independent small checks for selector_parity.md. No solver dependencies."""
from itertools import combinations, permutations, product
from random import Random

from .rank_selection import affine, compress, parity, rows_of
from .selector_parity import (advance, coefficient, fit_contradiction,
                              linked_formula, product_probe, recover)


def passes(rows, x):
    return all(any(parity(a, x) == b for a, b in pair) for pair in rows)


def choices(core, y):
    return [pair[(y >> i) & 1] for i, pair in enumerate(core.rows)]


def exact(core, y):
    rows = choices(core, y)
    return int(sum(all(parity(a, x) == b for a, b in rows)
                   for x in range(1 << len(core.columns))) == 1)


def boxes():
    rng = Random(503)
    count = 0
    for n in range(5):
        for _ in range(18):
            factors = [tuple(affine(rng.randrange(1 << n), rng.randrange(2))
                             for _ in range(2)) for _ in range(rng.randrange(7))]
            rows = rows_of(n, factors)
            core = compress(n, factors)
            c = len(core.rows)
            table = [exact(core, y) for y in range(1 << c)]
            assert any(table) == any(passes(rows, x) for x in range(1 << n))
            coeff = [coefficient(core, s) for s in range(1 << c)]
            for y, expected in enumerate(table):
                assert sum(v for s, v in enumerate(coeff) if not s & ~y) % 2 == expected
            for modes in product(range(3), repeat=c):
                hit = sum(value for y, value in enumerate(table)
                          if all(t == 2 or (y >> i) & 1 == t
                                 for i, t in enumerate(modes))) % 2
                result = recover(core, modes)
                assert bool(result) == bool(hit)
                if result:
                    sel, word = result
                    assert passes(rows, word)
                    assert all(t == 2 or (sel >> i) & 1 == t
                               for i, t in enumerate(modes))
                    assert all(parity(a, word) == b for a, b in (rows[j][sel >> i & 1]
                               for i, j in enumerate(core.names)))
                count += 1
    print("90 small systems, product parity and recovery checks", count)


def block(terms):
    return compress(2, [(affine(1, 1 ^ (p & 1)), affine(2, 1 ^ (p >> 1)))
                        for p in terms])


def mask_bound():
    no = block(range(4))
    assert all(product_probe(no, modes) is None for modes in product(range(3), repeat=4))
    for target in range(4):
        family = [block([target ^ p for p in order + order[:1]])
                  for order in permutations((1, 2, 3))]
        assert all(core.names == tuple(range(4)) for core in family)
        counts = [sum(product_probe(core, modes) is not None for core in family)
                  for modes in product(range(3), repeat=4)]
        assert max(counts) == 2
    print("fixed masks, best hit count per target 2 of 6")


def linked():
    for nv, clauses in [(0, []), (1, []), (2, [(1, -2, 1)]),
                        (1, [(1, 1, 1), (-1, -1, -1)]),
                        (2, [(1, -2, 1), (2, 2, 2)]),
                        (3, [(1, -1, 2), (-1, 3, 1)])]:
        n, factors, pins, links = linked_formula(nv, clauses)
        core = compress(n, factors)
        assert core.names == tuple(range(len(factors))) and len(core.columns) == n
        assert passes(core.rows, 0)
        endpoints = [v for i, j, b in links for v in (i, j)]
        assert len(set(endpoints + pins)) == len(endpoints + pins)
        free = sorted(set(core.names)-set(pins)-{i for i, j, b in links})
        total = 0
        for bits in product(range(2), repeat=len(free)):
            y = sum(b << i for b, i in zip(bits, free))
            for i, j, b in links:
                y |= (b ^ (y >> j & 1)) << i
            # Independent elimination, least significant pivot first.
            pivots = {}
            for a, _ in choices(core, y):
                while a and a & -a in pivots:
                    a ^= pivots[a & -a]
                if a:
                    pivots[a & -a] = a
            total += len(pivots) == n
        expected = sum(all(any(bits[abs(lit)-1] == (lit > 0) for lit in cl)
                           for cl in clauses) for bits in product(range(2), repeat=nv))
        assert total == expected
    print("linked reductions, six matching counts")


def monomials(c, degree):
    masks = [sum(1 << i for i in ix) for k in range(degree+1)
             for ix in combinations(range(c), k)]
    start = (1 << len(masks))-1
    return start, [tuple(tuple(1 << j if b or not m >> i & 1 else 0
                               for j, m in enumerate(masks)) for b in range(2))
                   for i in range(c)]


def check_machine(core, start, layers, outputs):
    for y in range(1 << len(core.rows)):
        state = start
        for i, layer in enumerate(layers):
            state = advance(state, layer[y >> i & 1])
        linear = rhs = 0
        for (a, b), mask in zip(choices(core, y), outputs):
            if parity(mask, state):
                linear ^= a
                rhs ^= b
        assert (linear, rhs) == (0, 1)


def fit():
    # Five two-dimensional subspaces partition the 15 nonzero masks.
    planes = [(1, 2), (4, 8), (5, 10), (9, 14), (13, 6)]
    assert len({v for a, b in planes for v in (a, b, a ^ b)}) == 15
    core = compress(4, [(affine(a, 1), affine(b, 1)) for a, b in planes])
    assert len(core.rows) == 5 and not any(passes(core.rows, x) for x in range(16))
    for d in range(6):
        start, layers = monomials(5, d)
        out = fit_contradiction(core, start, layers)
        if out is not None:
            check_machine(core, start, layers, out)
            break
    assert 2 <= d <= 5
    print("five planes, minimum degree of contradiction map", d)
    rng = Random(503)
    for _ in range(60):
        factors = [tuple(affine(rng.randrange(4), rng.randrange(2)) for _ in range(2))
                   for _ in range(rng.randrange(1, 5))]
        core = compress(2, factors)
        c = len(core.rows)
        start = rng.randrange(4)
        layers = [tuple(tuple(rng.randrange(4) for _ in range(2))
                        for _ in range(2)) for _ in range(c)]
        out = fit_contradiction(core, start, layers)
        if out is not None:
            check_machine(core, start, layers, out)
        possible = False
        for candidate in product(range(4), repeat=c):
            try:
                check_machine(core, start, layers, candidate)
            except AssertionError:
                continue
            possible = True
            break
        assert possible == (out is not None)
    print("60 width-two fits checked against every output map")


if __name__ == "__main__":
    boxes()
    mask_bound()
    linked()
    fit()
