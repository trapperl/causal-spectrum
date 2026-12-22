"""Finite algebra checks for global_elimination.md and global_rows.md.

Run from the parent research directory with python -B -m sudoku.global_elimination_checks.
Uses integer bitsets for polynomials, vectors and truth tables. Small inputs only.
"""
from itertools import combinations_with_replacement
from random import Random


def echelon(rows):
    pivots = {}
    for row in rows:
        while row:
            i = row.bit_length()-1
            if i not in pivots:
                pivots[i] = row
                break
            row ^= pivots[i]
    return pivots


def bits(x):
    while x:
        bit = x & -x
        yield bit.bit_length()-1
        x ^= bit


def multiply(mask, poly):
    # Multiply by the monomial indexed by mask, using x_i^2=x_i.
    result = 0
    for j in bits(poly):
        result ^= 1 << (mask | j)
    return result


def triple_checks():
    n = 3
    size = 1 << n
    variables = [1 << (1 << i) for i in range(n)]
    triples = list(combinations_with_replacement(range(n), 3))
    accepted = rejected = 0
    for chosen in range(1 << len(triples)):
        group = [triples[i] for i in bits(chosen)]
        failures = []
        for i, j, k in group:
            failures.extend((1 ^ variables[i] ^ variables[j] ^ variables[k],
                             1 << ((1 << i) | (1 << j))))
        solutions = [x for x in range(size)
                     if all(sum((x >> i) & 1 for i in row) == 1 for row in group)]
        first_yes = first_no = None
        for d in range(n+1):
            masks = [i for i in range(size) if i.bit_count() <= d]
            # A and H use all output monomials, including those above d.
            columns = [[multiply(mask, g) for g in failures] for mask in masks]
            basis_a = echelon(col for block in columns for col in block)
            basis_h = echelon(sum(col << (i*size) for i, col in enumerate(block))
                              for block in columns)
            if 0 in basis_a:
                assert not solutions
                if first_no is None:
                    first_no = d
            if len(basis_h) < len(masks):
                assert solutions
                if first_yes is None:
                    first_yes = d
        assert size - len(basis_h) == len(solutions) == size - len(basis_a)
        assert (first_yes is not None) == bool(solutions)
        assert (first_no is not None) == (not solutions)
        accepted += bool(solutions)
        rejected += not solutions
    print("All three-bit systems:", accepted, "satisfiable,", rejected, "impossible")


def eval_form(a, x):
    return ((2*x+1) & a).bit_count() & 1


def degree_tests():
    # Independent calculation using the truth values of monomials on *bad* points.
    rng = Random(81443)
    tested = 0
    for n in range(1, 7):
        for _ in range(120):
            checks = [(rng.randrange(2 << n), rng.randrange(2 << n))
                      for _ in range(rng.randrange(10))]
            selected, span = [], []
            for a, b in checks:
                enlarged = span + [a >> 1, b >> 1]
                if len(echelon(enlarged)) == len(enlarged):
                    selected.append((a, b))
                    span = enlarged
            leaves = {}
            bad = []
            for x in range(1 << n):
                if any(eval_form(a, x) & eval_form(b, x) for a, b in checks):
                    bad.append(x)
                else:
                    key = tuple((eval_form(a, x), eval_form(b, x)) for a, b in selected)
                    leaves[key] = leaves.get(key, 0) + 1
            if not leaves:
                continue
            assert all(c & (c-1) == 0 for c in leaves.values())
            p = len(selected)
            t = n - 2*p - (max(leaves.values()).bit_length()-1)
            for d in range(n+1):
                cols = [sum(1 << i for i, x in enumerate(bad) if x & mask == mask)
                        for mask in range(1 << n) if mask.bit_count() <= d]
                if len(echelon(cols)) < len(cols):
                    assert p+t <= d <= 2*p+t
                    tested += 1
                    break
            else:
                raise AssertionError("no accepting function on a nonempty support")
    print("Nonempty seeded residual systems with minimum degree checked:", tested)


def weighted_tests():
    # Truth masks for functions on six bits. A pair stores original and truncated forms.
    n, t = 6, 2
    full = (1 << (1 << n))-1
    masks = [sum(eval_form(a, x) << x for x in range(1 << n)) for a in range(2 << n)]
    rng = Random(401)
    changed = weighted = 0
    for _ in range(200):
        discarded = 0

        def expression():
            nonlocal discarded
            raw = low = 0
            for _ in range(3):
                term = full
                for _ in range(rng.choice([1, 2, 5, 6])):
                    term &= rng.choice(masks)
                raw ^= term
                if term and term.bit_count() < (1 << (n-t)):
                    discarded |= term
                else:
                    low ^= term
            return raw, low

        parents = [expression() for _ in range(8)]
        stages = []
        for _ in range(4):
            result = truncated = 0
            for x, y in parents:
                a, b = expression()
                result ^= a & x
                truncated ^= b & y
            # Retain the two values to test reuse in later steps. This checks
            # the pointwise identity, without assuming any degree bound on f.
            stages.append((result, truncated))
            parents.append((result, truncated))
        f = full ^ discarded
        assert f
        for raw, low in stages:
            assert (raw & f) == (low & f)
            changed += raw != low
            weighted += 1
    assert changed > 0
    print("Weighted identities:", weighted, "including", changed, "with changed raw output")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    triple_checks()
    degree_tests()
    weighted_tests()
