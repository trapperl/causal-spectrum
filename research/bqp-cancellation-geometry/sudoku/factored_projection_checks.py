"""Finite checks of projection, the ternary star basis and local curl argument."""
from itertools import combinations, combinations_with_replacement, product, permutations
from random import Random

from .factored_projection import canonical, exact_one, normalize, project, solve, value


def holds(rows, x):
    return all(any(value(v, x) for v in row) for row in rows)


def projection_tests():
    # All affine clauses on three variables, up to equivalent failure flats.
    clauses = {canonical(c) for i in range(4) for c in combinations(range(16), i)}
    clauses.remove(None)
    assert len(clauses) == 51
    count = 0
    for a, b in combinations_with_replacement(sorted(clauses), 2):
        for i in range(3):
            rows, _, _ = project((a, b), 2 << i)
            for x in range(8):
                assert holds(rows, x) == (holds((a, b), x) or holds((a, b), x ^ (1 << i)))
            count += 1
    print("Two-clause projections on three bits:", count)
    triples = list(combinations_with_replacement(range(3), 3))
    tests = 0
    for mask in range(1 << len(triples)):
        instance = [t for i, t in enumerate(triples) if mask & (1 << i)]
        answers = {x for x in range(8) if all(sum((x >> i) & 1 for i in t) == 1
                                              for t in instance)}
        for order in permutations(range(3)):
            word, _ = solve(3, exact_one(instance), order)
            assert (word in answers) if answers else (word is None)
            tests += 1
    print("Three-bit triple systems with all variable orders:", tests)
    rng = Random(314159)
    for _ in range(500):
        n = rng.randrange(2, 7)
        rows = [tuple(rng.randrange(2 << n) for _ in range(rng.randrange(1, 5)))
                for _ in range(rng.randrange(1, 8))]
        order = rng.sample(range(n), n)
        got, _ = solve(n, rows, order)
        answers = {x for x in range(1 << n) if holds(rows, x)}
        assert (got in answers) if answers else (got is None)
        assert normalize(rows) == normalize(tuple(reversed(rows)))
    print("Seeded affine systems:", 500)


# Slots are the six outgoing geometric directions, in positive/negative pairs.
D = (1, -1, 1, -1, 1, -1)
VECTORS = tuple(product(range(3), repeat=6))


def dot(f, y):
    return sum(a*b for a, b in zip(f, y)) % 3


def mod_star(f):
    return tuple((a - f[0]*b) % 3 for a, b in zip(f, D))


def dual_rows(columns):
    """Return the affine coefficient masks of the individual row indicators."""
    n = len(columns)
    rows = [col | (1 << (n+i)) for i, col in enumerate(columns)]
    for i in range(n):
        j = next(j for j in range(i, n) if rows[j] >> i & 1)
        rows[i], rows[j] = rows[j], rows[i]
        for j in range(n):
            if i != j and rows[j] >> i & 1:
                rows[j] ^= rows[i]
    assert all(row % (1 << n) == 1 << i for i, row in enumerate(rows))
    return [row >> n for row in rows]


def verify_roots(legal, vectors):
    columns = [(1 << len(legal))-1] + vectors
    flags = dual_rows(columns)

    def evaluate(mask):
        result = 0
        while mask:
            index = (mask & -mask).bit_length()-1
            result ^= columns[index]
            mask &= mask - 1
        return result

    def tree(indices):
        if len(indices) == 1:
            i = indices[0]
            assert evaluate(flags[i]) == 1 << i
            return flags[i]
        mid = len(indices)//2
        left, right = tree(indices[:mid]), tree(indices[mid:])
        assert not (evaluate(left) & evaluate(right))
        return left ^ right

    assert tree(list(range(len(legal)))) == 1
    # The first six representative pairs are single-edge traces. For a
    # ternary symbol a, the two trace values are (a != 0, a != 2).
    for j in range(6):
        a, b = 1 << (2*j+1), 1 << (2*j+2)
        for symbol, indicator in enumerate((1 ^ a, 1 ^ a ^ b, 1 ^ b)):
            indices = [i for i, y in enumerate(legal) if y[j] == symbol]
            assert tree(indices) == indicator


def star_tests():
    reps = {mod_star(f) for f in VECTORS}
    reps.remove((0,)*6)
    edges = [tuple(int(i == j) for i in range(6)) for j in range(6)]
    signed_edges = {mod_star(tuple(a*t for a in e)) for t in (1, -1) for e in edges}
    rest = reps - signed_edges
    paired = edges + [f for f in sorted(rest) if f < tuple(-x % 3 for x in f)]
    assert (len(reps), len(signed_edges), len(rest), len(paired)) == (242, 12, 230, 121)
    for charge in range(3):
        legal = [y for y in VECTORS if dot(D, y) == charge]
        # Tr(omega**a) = 0 exactly for a = 0 in F4.
        vectors = [sum(1 << i for i, y in enumerate(legal) if (dot(f, y)+b) % 3)
                   for f in paired for b in (0, 1)]
        assert len(legal) == 243
        # Rank of the 242 coordinates plus the constant on the legal star.
        assert len(canonical([(v << 1) for v in vectors + [(1 << 243)-1]])) == 243
        verify_roots(legal, vectors)
    print("Local binary ranks: 243 each. Verified 3 normalization and 54 shared edge roots.")
    # Curls through the origin are differences of signed slot values.
    # Check exactly which tags can have their nonzero squares all touching
    # one particular incident edge, and the minimum number of such squares.
    squares = [(i, j) for i, j in combinations(range(6), 2) if i//2 != j//2]
    for f in reps:
        active = [(i, j) for i, j in squares if (D[i]*f[i]-D[j]*f[j]) % 3]
        assert len(active) >= 4
        for index, e in enumerate(edges):
            localized = all(index in ij for ij in active)
            assert localized == (f in (mod_star(e), mod_star(tuple(-x for x in e))))
    print("Nonconstant local character classes checked:", len(reps))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    projection_tests()
    star_tests()
