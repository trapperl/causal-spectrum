"""Finite checks for total_work.md. Run from the parent research directory.

The test uses the existing elimination code. No calls from the project solvers.
Encoded affine forms store the constant in bit zero.
"""
from functools import lru_cache
from itertools import combinations, product
from random import Random

from .nonlinear import affine_product, basis, forms, insert, packing, substitute


def slices(r, checks):
    """Return p and the rank (or inconsistency) on each of the 3**p leaves."""
    selected, controls = [], ()
    planes = [(a >> 1, b >> 1) for a, b in checks]
    for pair, plane in zip(checks, planes):
        extended = basis((*controls, *plane))
        if len(extended) == len(controls) + 2:
            selected.append(pair)  # Save actual affine factors, including constants.
            controls = extended
    assert len(controls) == len(packing(planes)) == 2 * len(selected)
    ranks = []
    for values in product(((0, 0), (0, 1), (1, 0)), repeat=len(selected)):
        pins = {}
        for pair, choice in zip(selected, values):
            for expr, bit in zip(pair, choice):
                insert(pins, expr ^ bit)
        assert 0 not in pins and len(pins) == len(controls)
        change = forms(pins, r)
        rows = {}
        for a, b in checks:
            insert(rows, affine_product(substitute(a, change), substitute(b, change)))
        ranks.append(None if 0 in rows else len(rows))
    return len(selected), ranks


def rank(rows):
    """Exact rank over the rationals by integer elimination."""
    pivots = {}
    for row in rows:
        for i in range(len(row)):
            x = row[i]
            if x:
                if i not in pivots:
                    pivots[i] = row
                    break
                old = pivots[i]
                row = [a * old[i] - b * x for a, b in zip(row, old)]
    return len(pivots)


@lru_cache(None)
def minimum_terms(r, solutions):
    # A coefficient vector on a frequency set exists iff the matrix of
    # characters evaluated at failed points has a nontrivial kernel.
    cube = range(1 << r)
    dead = [x for x in cube if x not in solutions]
    for k in range(1, len(cube) + 1):
        for frequencies in combinations(cube, k):
            rows = [[(-1) ** ((x & y).bit_count()) for y in frequencies] for x in dead]
            if rank(rows) < k:
                return k
    raise AssertionError("nonempty solution set expected")


def check(r, checks, spectral=False):
    p, ranks = slices(r, checks)
    assert len(ranks) == 3**p
    feasible = [t for t in ranks if t is not None]
    count = sum(1 << (r - 2*p - t) for t in feasible)
    def bit(a, x):
        return (a & (2*x+1)).bit_count() % 2
    solutions = tuple(x for x in range(1 << r)
                      if all(not (bit(a, x) and bit(b, x)) for a, b in checks))
    assert count == len(solutions)
    if count:
        t = min(feasible)
        assert 1 << (r-2*p-t) <= count <= 3**p * (1 << (r-2*p-t))
        if spectral:
            k = minimum_terms(r, solutions)
            assert 1 << (p+t) <= k <= 1 << (2*p+t), (r, checks, p, t, k, solutions)
    return p, count


def main():
    # One constraint per distinct forbidden affine flat of codimension two.
    checked = 0
    for r in (2, 3):
        by_flat = {}
        for a, b in combinations(range(2, 2 << r), 2):
            if a >> 1 == b >> 1:
                continue
            flat = tuple(x for x in range(1 << r)
                         if (a & (2*x+1)).bit_count() % 2 and (b & (2*x+1)).bit_count() % 2)
            by_flat[flat] = (a, b)
        assert len(by_flat) == (4 if r == 2 else 28)
        for length in range(1 + (4 if r == 2 else 3)):
            for checks in combinations(by_flat.values(), length):
                check(r, checks, True)
                checked += 1
    print("Small systems with spectral checks on nonempty supports:", checked)
    # Include p=2 at a dimension where full enumeration of dictionaries is larger.
    assert check(4, [(2, 4), (8, 16)], True) == (2, 9)
    print("Independent pairs: K =", minimum_terms(4, tuple(
        x for x in range(16) if x & 3 != 3 and x & 12 != 12)))
    print("Distinct nonempty supports with exact K:", minimum_terms.cache_info().currsize)
    rng = Random(12014)
    for r in range(1, 10):
        for _ in range(100):
            checks = [(rng.randrange(2 << r), rng.randrange(2 << r))
                      for _ in range(rng.randrange(2*r+1))]
            check(r, checks)
    print("Additional exhaustive counts for seeded systems:", 900)
    for p in range(2, 7):
        checks = [(a ^ c, b ^ c)
                  for a, b in combinations([2 << i for i in range(2*p)], 2)
                  for c in (0, 1)]
        assert check(2*p, checks) == (p, 0)
    print("Full negative traversals:", [3**p for p in range(2, 7)])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
