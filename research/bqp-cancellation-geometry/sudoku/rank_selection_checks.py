"""Exhaustive and random checks for the affine selection argument."""
from itertools import combinations, combinations_with_replacement, product
from random import Random

from .rank_selection import (affine, basis, compile_reduced, compress,
                             evaluate, parity, rows_of, saturate, select,
                             selector_search)


def good(rows, x):
    return all(any(parity(a, x) == b for a, b in pair) for pair in rows)


def check(n, factors, all_completions=False):
    rows = rows_of(n, factors)
    witnesses = {x for x in range(1 << n) if good(rows, x)}
    best = max(len(basis(dict(enumerate(t)))) for t in product(*rows))
    chosen, names = select(rows)
    assert len(chosen) == best
    core = compress(n, factors)
    h, c = len(core.columns), len(names)
    assert core.deficit == len(rows)-best
    for x in witnesses:
        z, selected = saturate(n, factors, x)
        assert z in witnesses and len(basis(selected)) == best
        assert all(parity(a, z) == b for a, b in selected.values())
    if witnesses:
        assert len(witnesses) >= 1 << (n-best)
    reduced = [x for x in range(1 << h) if good(core.rows, x)]
    assert bool(reduced) == bool(witnesses)
    assert all(core.lift(x) in witnesses for x in reduced)

    out = selector_search(n, factors)
    assert (out in witnesses) if witnesses else out is None
    out, terms = compile_reduced(n, factors)
    if witnesses:
        assert out in witnesses and not terms
    else:
        assert out is None
        for x in range(1 << n):
            hits = 0
            for i, phase, eqs in terms:
                assert not phase and i in names
                if all(parity(sum(e), x) == (0 in e) for e in eqs):
                    hits += int(not good([rows[i]], x))
            assert hits == 1

    if all_completions:
        possible = False
        for bits in range(1 << c):
            selected = [pair[bits >> i & 1] for i, pair in enumerate(core.rows)]
            expected = len(basis(dict(enumerate(selected)))) == h and any(
                all(parity(a, x) == b for a, b in selected) for x in reduced)
            hits = []
            for js in combinations(range(c), c-h):
                hits.append(evaluate(core, bits, [1 << j for j in js]))
            assert any(hits) == expected
            possible |= any(hits)
        assert possible == bool(witnesses)
    return len(witnesses)


def split_family(a, b, satisfiable):
    # Category x=0 activates the first odd list and x=1 the second.
    n = a+b-1
    pairs = []
    start = 1
    for bit, size in enumerate((a, b)):
        control = affine(1, 1 ^ bit)
        mask = 0
        for i in range(size-1):
            v = 1 << (start+i)
            mask ^= v
            pairs.append((control, affine(v, 0)))
        pairs.append((control, affine(mask, int(not (satisfiable and bit)))))
        start += size-1
    return n, pairs


if __name__ == "__main__":
    forms = [affine(a, b) for a in range(4) for b in range(2)]
    pairs = list(combinations_with_replacement(forms, 2))
    count = wins = 0
    for length in range(4):
        for data in combinations_with_replacement(pairs, length):
            wins += bool(check(2, data, True))
            count += 1
    print("All two-bit multisets through three checks:", count, "SAT:", wins)
    rng = Random(173)
    for i in range(500):
        n = rng.randrange(8)
        choices = [affine(a, b) for a in range(1 << n) for b in range(2)]
        data = [tuple(rng.choices(choices, k=2)) for _ in range(rng.randrange(9))]
        check(n, data, i < 80)
    print("500 seeded systems passed")
    for a, b in product(range(2, 6), repeat=2):
        for sat in (False, True):
            n, pairs = split_family(a, b, sat)
            core = compress(n, pairs)
            assert core.deficit == 1 and len(core.columns) == n
            assert bool(check(n, pairs, a+b <= 6)) == sat
    print("32 full-core systems with one excess row passed")
