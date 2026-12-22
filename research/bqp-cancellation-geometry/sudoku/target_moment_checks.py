"""Finite verification of target_moments.md. Python 3.10+, no solver changes."""
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import comb


def rank(rows):
    pivots = {}
    for row in rows:
        row = list(map(Fraction, row))
        for i in range(len(row)):
            c = row[i]
            if not c:
                continue
            if i not in pivots:
                pivots[i] = [x/c for x in row]
                break
            row = [x-c*y for x, y in zip(row, pivots[i])]
    return len(pivots)


def histogram(values, m):
    counts = [0]*(m+1)
    for value in values:
        counts[value] += 1
    return counts


def moment_checks():
    triples = list(combinations_with_replacement(range(3), 3))
    tested = 0
    for subset in range(1 << len(triples)):
        rows = [row for i, row in enumerate(triples) if subset >> i & 1]
        # For each original triple aggregate the two failure bits as integers.
        values, count = [], 0
        for x in product(range(2), repeat=3):
            values.append(sum((1 ^ x[a] ^ x[b] ^ x[c]) + x[a]*x[b] for a, b, c in rows))
            count += all(x[a]+x[b]+x[c] == 1 for a, b, c in rows)
        m = 2*len(rows)
        moments = [sum(v**i for v in values) for i in range(2*m+2)]
        # Lagrange polynomial for zero, in the ordinary power basis.
        coeffs = [Fraction(1)]
        for j in range(1, m+1):
            coeffs = [a-b/j for a, b in zip(coeffs+[0], [Fraction(0)]+coeffs)]
        assert sum(c*u for c, u in zip(coeffs, moments)) == count
        # Compress test cost by deduplicating spectra; use the full degree m.
        yield m, tuple(moments), count
        tested += 1
    print("Three-bit systems checked by scalar projection:", tested)


def check_rank():
    histograms = set(moment_checks())
    for m, moments, count in histograms:
        def hankel(shift):
            return [moments[i+shift:i+shift+m+1] for i in range(m+1)]
        assert rank(hankel(0))-rank(hankel(1)) == int(count > 0)
    print("Distinct moment records checked by rank:", len(histograms))


def outputs(secret, word):
    h, s = secret
    total = 0
    for i, (slot, mask) in enumerate(zip(h, s)):
        x = (word >> (6*i)) & 7
        u, z, w = ((word >> (6*i+j)) & 1 for j in (3, 4, 5))
        a, b, c = (x >> j & 1 for j in range(3))
        first = [z*w, z*(1-w)]
        first.insert(slot, (1-z)*u)
        second = [a*(1-b), b*(1-c), c*(1-a), a*b]
        total |= sum(bit << (7*i+j) for j, bit in enumerate(first+second))
    return total


def parity(secret, word):
    _, s = secret
    return sum(((word >> (6*i)) & (mask | 8)).bit_count()
               for i, mask in enumerate(s)) % 2


def distributions(secret):
    k = len(secret[0])
    counts = [[0]*(1 << (7*k)) for _ in range(2)]
    for word in range(1 << (6*k)):
        counts[parity(secret, word)][outputs(secret, word)] += 1
    return counts


def transforms(values):
    # Superset sums for failure intersections and Walsh sums for parity queries.
    intersections = list(values)
    walsh = list(values)
    for j in range(len(values).bit_length()-1):
        bit = 1 << j
        for i in range(len(values)):
            if i & bit:
                continue
            intersections[i] += intersections[i+bit]
            a, b = walsh[i], walsh[i+bit]
            walsh[i], walsh[i+bit] = a+b, a-b
    return intersections, walsh


def check_queries():
    # The two transforms of a signed difference tensorize across blocks.
    hits = [[0]*128 for _ in range(2)]
    baseline = None
    diffs = {}
    for h, s in product(range(3), range(1, 8)):
        yes, no = distributions(((h,), (s,)))
        assert yes[0] == 2 and no[0] == 0
        combined = [a+b for a, b in zip(yes, no)]
        if baseline is None:
            baseline = combined
        assert baseline == combined
        diff = [a-b for a, b in zip(yes, no)]
        diffs[h, s] = diff
        for kind, ans in enumerate(transforms(diff)):
            for mask, v in enumerate(ans):
                if v:
                    assert mask.bit_count() >= 2
                    hits[kind][mask] += 1
    assert max(hits[0]) <= 7 and max(hits[1]) <= 12
    print("All 21 one-block secrets, 128 masks each. Peak hits:", list(map(max,hits)))
    # Explicitly check tensorization and low-order moment equality with two blocks.
    for h, s in [((0,1),(1,2)), ((2,0),(3,5)), ((1,1),(7,4))]:
        yes, no = distributions((h, s))
        assert yes[0] == 4 and no[0] == 0
        left, right = [diffs[i] for i in zip(h,s)]
        assert all(y-n == left[a & 127]*right[a >> 7] for a, (y,n) in enumerate(zip(yes,no)))
        for k in range(4):
            assert sum((y-n)*a.bit_count()**k for a,(y,n) in enumerate(zip(yes,no))) == 0
    print("Three two-block distributions verified")


def check_unique():
    # Compile the small predicate as a truth-table selector, right at the
    # failure-bit level. Legal word flags are exactly-one on a single list.
    for table in range(16):
        legal = [(0,0)] + [(1,i) for i in range(4) if table >> i & 1]
        vals = []
        for t, x, flags in product(range(2), range(4), range(1 << len(legal))):
            # odd parity, pair exclusions, and agreement of t and both input bits
            fail = 1 ^ (flags.bit_count() & 1)
            fail += comb(flags.bit_count(), 2)
            for j in range(3):
                actual = (4*t+x) >> j & 1
                expected = sum((flags >> i & 1)*((4*tag+w) >> j & 1)
                               for i, (tag,w) in enumerate(legal)) % 2
                fail += actual ^ expected
            vals.append(2*fail+t)
        hist = histogram(vals, max(vals))
        assert hist[0] == 1 and hist[1] == table.bit_count()
    print("Unique-solution encoding verified for all 16 two-bit predicates")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check_rank()
    check_queries()
    check_unique()
