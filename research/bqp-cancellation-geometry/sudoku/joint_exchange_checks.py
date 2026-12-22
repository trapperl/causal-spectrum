"""All two-bit tests for the archived doubled-color encoding, modulo symmetries."""
from collections import Counter
from itertools import combinations, permutations, product
from random import Random

from . import joint_exchange as je, partners, strip_probes


def example():
    cycle = [(i, (i+1) % 5) for i in range(5)]
    edges = cycle + [(i, 5+j) for a, b in cycle for i, j in ((a, b), (b, a))]
    return 11, sorted(tuple(sorted(e)) for e in edges + [(i, 10) for i in range(5, 10)])


def encode(n, edges):
    clauses = list(strip_probes.triples(n, edges))
    names = sorted(set(x for row in clauses for x in row))
    ids = {x: i for i, x in enumerate(names)}
    return names, [tuple(ids[x] for x in row) for row in clauses]


def symmetries(names, rows):
    ids = {x: i for i, x in enumerate(names)}
    old = {tuple(sorted(row)) for row in rows}
    for flip, direction, k, colors in product(range(2), (1, -1), range(5), permutations(range(3))):
        def vertex(v):
            return v if v == 10 else 5*(v//5) + (k+direction*v) % 5

        def image(x):
            if x[0] == 2:
                i, j = sorted((vertex(x[1]), vertex(x[2])))
                return 2, i, j, colors[x[-1]]
            return x[0] ^ flip, vertex(x[1]), colors[x[-1]]

        p = tuple(ids[image(x)] for x in names)
        assert len(set(p)) == len(names)
        assert {tuple(sorted(p[x] for x in row)) for row in rows} == old
        yield p


def close(rows, size, failed):
    # Each indicator has two choices 2i (false), 2i+1 (true).
    units = [3 << (2*i) for i in range(size)]
    units += [sum(1 << (2*i+1) for i in row) for row in rows]
    live = (1 << (2*size))-1
    allowed = {1 << i: live for i in range(2*size)}
    for group in units:
        for bit in partners.bitlist(group):
            allowed[bit] &= ~(group ^ bit)
    for pair in failed:
        a, b = [1 << (2*i+v) for i, v in pair]
        allowed[a] &= ~b
        allowed[b] &= ~a
    remaining, allowed = partners.filter_pairs(live, units, allowed)
    if not remaining:
        return "contradiction"
    return dict(literals=remaining.bit_count(),
                pairs=sum((allowed[x] & remaining & ~x).bit_count()
                          for x in partners.bitlist(remaining))//2)


def pairs():
    names, rows = encode(*example())
    size = len(names)
    group = list(symmetries(names, rows))
    tests = {((i, a), (j, b)) for i, j in combinations(range(size), 2)
             for a, b in product(range(2), repeat=2)}
    print("Indicators", size, "triples", len(rows), "tests", len(tests), "symmetries", len(group))
    totals, orbits = Counter(), Counter()
    failed = {"integer": set(), "fractional": set()}
    while tests:
        pair = min(tests)
        orbit = {tuple(sorted((p[i], b) for i, b in pair)) for p in group}
        assert orbit <= tests
        tests -= orbit
        status = je.test(rows, size, pair)
        orbits[status] += 1
        totals[status] += len(orbit)
        if status != "survives":
            failed[status].update(orbit)
    print("Orbits", dict(orbits), "totals", dict(totals))
    assert totals == {"fractional": 738, "integer": 720, "survives": 30042}
    for c, v, d in product(range(3), range(5), range(3)):
        if c != d:
            assert tuple(sorted(((names.index((0,10,c)), 1),
                                 (names.index((0,v,d)), 1)))) in failed["integer"]
    for name, bans in (("Control", set()), ("Fractional", failed["fractional"]),
                       ("Joint", failed["fractional"] | failed["integer"])):
        outcome = close(rows, size, bans)
        print(name, "after closure", outcome)
        assert (outcome == "contradiction") == (name == "Joint")


def controls():
    rng = Random(90210)
    totals = Counter()
    for _ in range(80):
        n = rng.randrange(3, 9)
        rows = [tuple(rng.sample(range(n), 3)) for _ in range(rng.randrange(1, 10))]
        if len(set().union(*rows)) != n:
            rows.append(tuple(range(n)))
        pins = tuple((i, rng.randrange(2)) for i in rng.sample(range(n), 2))
        feasible = any(all(x[i] == a for i, a in pins) and
                       all(sum(x[j] for j in r) == 1 for r in rows) for x in product(range(2), repeat=n))
        status = je.test(rows, n, pins)
        assert not feasible or status == "survives"
        totals[feasible, status] += 1
    print("Exhaustive controls", dict(totals))
    # Every three out of four must sum to one. A fractional third works,
    # but the sum of the four equations forces 3 * total = 4.
    assert je.test(list(combinations(range(4), 3)), 4, ()) == "integer"
    for z, y in (([1, 2], [0]), ([1, 1], [1]), ([0, 0], [0])):
        try:
            je.verify([{0: 1, 1: -1}], z, y)
        except ArithmeticError:
            continue
        raise AssertionError("bad certificate accepted")
    print("Divisibility control and three invalid support certificates checked")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    controls()
    pairs()
