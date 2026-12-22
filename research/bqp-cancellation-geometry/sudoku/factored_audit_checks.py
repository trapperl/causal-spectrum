"""Additional finite checks for factored_audit.md, using only the standard library."""
from itertools import combinations, product
from math import comb


def weighted_inferences():
    # Truth masks of all affine failure sets in the three-bit cube, including
    # the empty set (tautology) and the whole cube (contradiction).
    cube = range(8)
    full = 255
    flats = {0, full}
    for size in (1, 2, 4):
        for points in combinations(cube, size):
            if size == 4 and points[0] ^ points[1] ^ points[2] ^ points[3]:
                continue
            flats.add(sum(1 << x for x in points))
    assert len(flats) == 52
    # With a threshold of 1, lines or points are the discarded failure sets.
    wide = {mask for mask in flats if mask.bit_count() in (1, 2)}
    tests = mixed = 0
    for arity in range(1, 4):
        for parents in combinations(sorted(flats), arity):
            covered = killed = 0
            low = []
            for p in parents:
                covered |= p
                if p in wide:
                    killed |= p
                else:
                    low.append(p)
            # Multiplication by any permitted f is zero outside this mask.
            allowed = full ^ killed
            for conclusion in flats:
                if conclusion & ~covered:
                    continue
                tests += 1
                if conclusion in wide:
                    continue
                if low and killed and (conclusion & killed) and (conclusion & allowed):
                    mixed += 1
                lhs = allowed & conclusion
                pending = lhs
                rhs = 0
                for p in low:
                    rhs ^= pending & p
                    pending &= ~p
                assert lhs == rhs
    assert mixed > 0
    print("Sound inferences checked:", tests, "including mixed cases:", mixed)


def circulation_checks():
    # Compute global oriented unit-square signatures independently of the
    # local signed-slot test. Store a label only at the tail of a shared edge.
    m = 7
    origin = (0, 0, 0)

    def move(u, i, sign=1):
        return tuple((x + sign*(j == i)) % m for j, x in enumerate(u))

    def distance(u, v):
        return sum(min(abs(a-b), m-abs(a-b)) for a, b in zip(u, v))

    def star(u):
        return [(u if sign == 1 else move(u, i, -1), i)
                for i in range(3) for sign in (1, -1)]

    vertices = list(product(range(m), repeat=3))
    # Curls of edge unit vectors, built from the four edges of each square.
    curls = {(u, i): [] for u in vertices for i in range(3)}
    for u in vertices:
        for i, j in combinations(range(3), 2):
            boundary = [(u, i, 1), (move(u, i), j, 1),
                        (move(u, j), i, -1), (u, j, -1)]
            for v, axis, sign in boundary:
                curls[v, axis].append(((u, i, j), sign))
    assert all(len(c) == 4 for c in curls.values())

    def signatures(u):
        def signature(label):
            out = {}
            for a, edge in zip(label, star(u)):
                for square, sign in curls[edge]:
                    out[square] = (out.get(square, 0) + a*sign) % 3
            return frozenset((s, a) for s, a in out.items() if a)
        # Last slot zero is a transversal modulo the incidence row.
        all_sigs = {signature(f+(0,)) for f in product(range(3), repeat=5)}
        assert len(all_sigs) == 243
        all_sigs.remove(frozenset())
        for i in (1, 3, 5):
            for a in (1, 2):
                all_sigs.remove(signature(tuple(a*(j == i) for j in range(6))))
        assert len(all_sigs) == 236
        return all_sigs

    center = signatures(origin)
    near = [u for u in vertices if 0 < distance(u, origin) <= 2]
    for u in near:
        assert center.isdisjoint(signatures(u))
    print("Distinct owned signatures at origin:", len(center),
          "neighbor offsets checked:", len(near))
    # Disjoint separated pairs, with every label choice and three alternate
    # neighboring centers. The set retains the exact signed square entries.
    far = [(3, 2, 0), (3, 2, 1), (2, 2, 1), (3, 3, 3)]
    combined = set()
    for u in far:
        assert distance(origin, u) >= 5
        for right in signatures(u):
            for left in center:
                combined.add(left | right)
    assert len(combined) == len(far)*236**2
    print("Distinct signed two-center selections:", len(combined))


def restriction_dimension():
    # For each affine flat in four bits compare the rank of degree <=k
    # restrictions against the exact dimension of Boolean polynomial functions.
    all_points = set(range(16))
    flats = {frozenset(all_points)}
    for a in range(1, 16):
        for b in (0, 1):
            hyp = {x for x in all_points if (a & x).bit_count() % 2 == b}
            flats.update(f & hyp for f in tuple(flats) if f & hyp)
    assert len(flats) == 307
    for f in flats:
        d = len(f).bit_length()-1
        pivots = {}
        for k in range(5):
            for a in range(16):
                if a.bit_count() != k:
                    continue
                row = sum(1 << x for x in f if x & a == a)
                while row and row.bit_length() in pivots:
                    row ^= pivots[row.bit_length()]
                if row:
                    pivots[row.bit_length()] = row
            assert len(pivots) == sum(comb(d, j) for j in range(k+1))
    print("Restriction ranks verified:", len(flats)*5)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    weighted_inferences()
    restriction_dimension()
    circulation_checks()
