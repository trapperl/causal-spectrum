"""Exact small controls for the separator proof. Run from the research directory."""
from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v9 import value
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import insert
from cancellation_geometry_v44 import phase_blocks, walsh
from cancellation_geometry_v45 import layout, monomial_oracle, predicate
from cancellation_geometry_v60 import readout_branches
from aligned_branch_decision import alignment
from supported_quadratic_checks import independent_walsh


def discover(first, n, width):
    """Pack oversized connected witnesses containing a surviving cubic triple."""
    if width < 1:
        raise ValueError("positive width required")
    graph = {bit: set() for bit in bitlist((1 << n) - 1)}
    for term in first:
        axes = tuple(bitlist(term))
        for bit in axes:
            graph[bit].update(other for other in axes if other != bit)
    remaining = set(graph)
    triples = [m for m in sorted(first) if m.bit_count() == 3]
    boundary, pieces = 0, []

    def grow(seeds, limit):
        queue = list(seeds)
        seen = set(queue)
        for vertex in queue:
            if len(seen) >= limit:
                break
            for other in sorted((graph[vertex] & remaining) - seen):
                queue.append(other)
                seen.add(other)
                if len(seen) >= limit:
                    break
        return seen

    for triple in triples:
        seeds = tuple(bitlist(triple))
        if not remaining.issuperset(seeds):
            continue
        seen = grow(seeds, max(3, width + 1))
        remaining.difference_update(seen)
        if len(seen) > width:
            boundary |= sum(seen)
        else:
            pieces.append(sum(seen))
    while remaining:
        seen = grow([min(remaining)], n + 1)
        remaining.difference_update(seen)
        pieces.append(sum(seen))
    return boundary, pieces


def assignments(mask):
    row = mask
    while True:
        yield row
        if row == 0:
            break
        row = (row - 1) & mask


def signed_labels(weights, denominator):
    """A uniform (local frequency, sign) lookup representing a signed measure."""
    labels = [(w, int(v < 0)) for w, v in weights.items() for _ in range(2 * abs(v))]
    missing = denominator - sum(map(abs, weights.values()))
    assert missing >= 0
    labels.extend([(0, 0), (0, 1)] * missing)
    assert len(labels) == 2 * denominator
    signed = Counter()
    for w, sign in labels:
        signed[w] += (-1) ** sign
    assert all(signed[w] == 2 * v for w, v in weights.items())
    return labels


def exact_expansion(first, second, n, shift, boundary, pieces, diagonal=False):
    """Small exhaustive evaluation of the pair identity, independent of the PRG."""
    readout = derivative(second, shift)
    rows = {}
    for a in assignments(boundary):
        const = value(first, a)
        tables = []
        for mask in pieces:
            points = sorted(assignments(mask))
            signs = [(-1) ** (value(first, a | x) ^ const) for x in points]
            tables.append(dict(zip(points, walsh(signs))))
        rows[a] = const, tables
    total = 0
    for a, (ca, left) in rows.items():
        for b, (cb, right) in rows.items():
            if diagonal and a != b:
                continue
            weights = []
            for mask, x, y in zip(pieces, left, right):
                table = {w: v * y[w ^ (mask & shift)] for w, v in x.items()}
                signed_labels(table, len(x) ** 2)
                weights.append(table)
            for u in assignments(boundary):
                sign = ca ^ cb ^ (((a ^ b) & u).bit_count() % 2) ^ ((b & shift).bit_count() % 2)
                for bins in product(*weights):
                    term = (-1) ** (sign ^ value(readout, u | sum(bins)))
                    for table, w in zip(weights, bins):
                        term *= table[w]
                    total += term
    return (1 - Fraction(total, 1 << (2*n))) / 2


def check_quadratic_pair(rng, n):
    """Independently recover the affine intersection and inspect its full sign ANF."""
    pool = [m for m in range(1 << n) if m.bit_count() <= 2]
    phases = [{m for m in pool if rng.getrandbits(1)} for _ in range(2)]
    left, right = [walsh([1-2*value(f,x) for x in range(1 << n)]) for f in phases]
    shift = rng.randrange(1 << n)
    weights = [x * right[w ^ shift] for w, x in enumerate(left)]
    support = [w for w, x in enumerate(weights) if x]
    if not support:
        return False
    pivot = {}
    origin = support[0]
    basis = [w ^ origin for w in support if insert(pivot, w ^ origin)]
    points = [origin]
    for axis in basis:
        points += [w ^ axis for w in points]
    assert set(points) == set(support)
    ranks = [(sum(v != 0 for v in table)).bit_length()-1 for table in (left,right)]
    assert all(r % 2 == 0 for r in ranks)
    magnitude = 1 << (2*n-sum(ranks)//2)
    assert {abs(weights[w]) for w in points} == {magnitude}
    assert len(points)*magnitude <= 1 << (2*n)
    coefficients = [int(weights[w] < 0) for w in points]
    for axis in (1 << i for i in range(len(basis))):
        for m in range(len(points)):
            if m & axis:
                coefficients[m] ^= coefficients[m ^ axis]
    assert all(m.bit_count() <= 2 for m,c in enumerate(coefficients) if c)
    return True


def star_family(t, h):
    stride = 2*h + 1
    hubs = [1 << (stride*j) for j in range(t)]
    x = [[a << (2*i+1) for i in range(h)] for a in hubs]
    first = {a | bit | (bit << 1) for a, group in zip(hubs, x) for bit in group}
    readout = set(x[0])
    readout.update(u | v | w for group in x[3:] for u,v,w in product(x[1], x[2], group))
    for i in range(h):
        axis = 1 << (stride*t + 3*i)
        first.add(7 * axis)
        readout.update(u | v | axis for u,v in product(x[1], x[2]))
    return stride*t + 3*h, first, {hubs[0] | monomial for monomial in readout}


def main():
    rng = Random(7319)
    for trial in range(48):
        n = 2 + trial % 5
        first = {m for m in range(1 << n) if m.bit_count() <= 3 and rng.random() < .18}
        second = {m for m in range(1 << n) if m.bit_count() <= 4 and rng.random() < .13}
        shift = rng.randrange(1 << n)
        boundary, pieces = discover(first, n, 2)
        assert exact_expansion(first, second, n, shift, boundary, pieces) == independent_walsh(first, second, n, shift)
    quadratic_hits = sum(check_quadratic_pair(rng, 1 + j % 8) for j in range(96))
    assert 0 < quadratic_hits < 96
    print("quadratic pairs", quadratic_hits, "nonempty intersections,", 96-quadratic_hits, "empty")
    # Dropping the off-diagonal terms changes even the promised answer's probability.
    first, second, shift = {3}, {3}, 1
    p = exact_expansion(first, second, 2, shift, 2, [1])
    dephased = exact_expansion(first, second, 2, shift, 2, [1], diagonal=True)
    gates, output = layout(2, monomial_oracle(2, first), monomial_oracle(2, second), [0])
    assert p == reference(gates, output)[0] == 0 and dephased == Fraction(1, 2)
    print("48 exact Walsh comparisons; coherent control", p, "diagonal only", dephased)
    for t in (4, 5):
        n, first, second = star_family(t, 1)
        got = independent_walsh(first, second, n, 1)
        assert got == Fraction(17,64) - Fraction(1, 1 << (t+4))
        gates, output = layout(n, monomial_oracle(n, sorted(first)), monomial_oracle(n, sorted(second)), [0])
        data, prefix, m1, middle, m2, shift, flip = next(phase_blocks(gates, output))
        assert predicate(data, prefix[n:], m1) == first and predicate(data, middle, m2) == second
        assert shift == {0} and not flip
        _, (f0, f1) = readout_branches(first, second, n, 1)
        assert alignment(f0, f1, n-1) is None
        print("stars", t, "data wires", n, "probability", got, "alignment absent")
    for t in (4, 5, 6):
        # Separator depends only on the first phase. Avoid expanding the quartic.
        h = 1 << t
        stride = 1 + 2*h
        first = {((1 | (3 << (2*i+1))) << (stride*j)) for j in range(t) for i in range(h)}
        for i in range(h):
            first.add(7 << (stride*t + 3*i))
        n = stride*t + 3*h
        boundary, pieces = discover(first, n, 3)
        assert boundary.bit_count() == 4*t and max(map(int.bit_count, pieces)) <= 3
        print("data wires", n, "found separator", boundary.bit_count(), "optimum", t)


if __name__ == "__main__":
    main()
