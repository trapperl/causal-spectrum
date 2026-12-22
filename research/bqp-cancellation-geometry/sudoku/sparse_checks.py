"""Replay the strip theorem. Standard library, assertions required."""
from collections import Counter
from itertools import combinations, product
from random import Random

from . import bands, nonlinear, profile_solver, sparse_strip as ss, strip_decision as sd
from .unique_checks import count_colorings


def source_answers(clauses, names):
    return [s for s in range(1 << len(names))
            if all(sum((s >> names.index(i)) & 1 for i in row) == 1 for row in clauses)]


def check_model():
    rng = Random(71028)
    for _ in range(2000):
        n = rng.randrange(1, 9)
        groups = [[rng.randrange(n) for _ in range(rng.choice([1, 2, 3, 3, 3]))]
                  for _ in range(rng.randrange(12))]
        good = any(all(sum(i >> x & 1 for x in row) == 1 for row in groups)
                   for i in range(1 << n))
        status, chosen, _ = sd.solve(groups, max_packing=None)
        assert status == ("sat" if good else "unsat")
        if good:
            assert all(sum(x in chosen for x in row) == 1 for row in groups)
    print("2000 exact-one systems, including repetitions and units, matched brute force")


def scrambled(g, rng):
    sides = []
    maps = []
    colors = rng.sample(range(3), 3)
    for _ in range(2):
        order = rng.sample(range(len(g.palette)), len(g.palette))
        sides.append([tuple(colors[t] for t in g.palette[i]) for i in order])
        maps.append({v: i for i, v in enumerate(order)})
    edges = [(maps[0][i], maps[1][j]) for i, j in g.color]
    return list(sd.strip_groups(*sides, edges))


def wiring():
    rng = Random(4637)
    test = [[(0, 1, 2)], [(0, 0, 0)], [(0, 1, 2), (1, 0, 3)],
            list(combinations(range(4), 3))]
    for _ in range(36):
        n = rng.randrange(3, 8)
        test.append([tuple(rng.sample(range(n), 3)) for _ in range(rng.randrange(1, 6))])
    stats = Counter()
    for clauses in test:
        g, names = ss.compile_triples(clauses)
        expected = source_answers(clauses, names)
        stats[bool(expected)] += 1
        assert count_colorings(g) == expected
        square = ss.latin(g)
        domains = ss.extract(square)
        assert set(domains) == set(g.color)
        assert all(d == set(g.palette[i]) & set(g.palette[j]) and 2 <= len(d) <= 3
                   for (i, j), d in domains.items())
        wide = [(i, j) for (i, j), d in domains.items() if len(d) == 3]
        assert len(wide) == len(set(i for i, _ in wide)) == len(set(j for _, j in wide)) == 2*len(clauses)
        for flip in (False, True):
            lists, target = ss.project(square, flip)
            assert all(len(row) in (2, 3) for row in lists)
            result = profile_solver.select(lists, target, 4096)
            assert result.count == len(expected) and result.layers == len(wide)
        groups = scrambled(g, rng)
        assert all(len(row) in (2, 3) for row in groups)
        status, _, info = sd.solve(groups, max_packing=None)
        assert info["bits"] == len(names)
        assert status == ("sat" if expected else "unsat")
        if len(clauses) == 4 and len(names) == 4 and not expected:
            assert sd.solve(groups)[0] == "unknown"
    print("40 formulas, exact source assignments vs all edge colorings, both strip counts, shuffled decisions", dict(stats))


def full():
    for clauses in [[(0, 1, 2)], [(0, 0, 0)]]:
        g, _ = ss.compile_triples(clauses)
        square = ss.latin(g)
        q = len(square)
        n = q*q
        grid = list(ss.board(square))
        rows, cols, boxes = bands.masks(grid, n, q)
        holes = {(i, j) for i in range(n) for j in range(n) if grid[i*n+j] == 0}
        assert holes == {(i, q*j) for i, j in g.color}
        allowed = (1 << n)-1
        for (i, j), options in ss.extract(square).items():
            assert allowed & ~(rows[i] | cols[q*j] | boxes[j]) == sum(1 << (q*c) for c in options)
        status, result, _ = sd.solve_grid(grid, max_packing=None)
        if status == "sat":
            assert 0 not in result and bands.masks(result, n, q)
            assert all(not x or x == y for x, y in zip(grid, result))
        assert (status == "sat") == (len(set(clauses[0])) == 3)
        print("Materialized side", n, "cells", n*n, "holes", len(holes), "all domains verified", status)


def limits():
    assert sd.solve_grid([0]*16)[0] == "unknown"
    assert sd.solve_grid([1, 1] + [0]*14)[0] == "unsat"
    for k in range(1, 5):
        clauses = [row for i in range(k) for row in combinations(range(4*i, 4*i+4), 3)]
        g, _ = ss.compile_triples(clauses)
        groups = list(sd.strip_groups(g.palette, g.palette, g.color))
        assert sd.solve(groups, max_packing=k-1)[0] == "unknown"
        status, _, info = sd.solve(groups, max_packing=None)
        assert status == "unsat" and info["packing"] == k and info["attempts"] == 3**k
    print("Checked cap versus contradiction, disjoint impossible blocks take 3, 9, 27, 81 attempts")


def separation():
    rng = Random(5747)
    for n in (2, 3, 4, 6, 12, 24):
        clauses = [(i, n+j, 2*n + i*n+j) for i, j in product(range(n), repeat=2)]
        g, names = ss.compile_triples(clauses)
        groups = scrambled(g, rng)
        status, chosen, info = sd.solve(groups)
        assert status == "sat" and info["private"] == n*n and info["packing"] == 0
        assert info["bits"] == len(names) and len(chosen) == len(g.color)
        print("Grid", n, "holes", len(chosen), info)
        if n <= 6:
            planes = [(1 << i, 1 << (n+j)) for i, j in product(range(n), repeat=2)]
            assert len(nonlinear.minimum(planes, n)) == n
            square = ss.latin(g)
            report = ss.count(square)
            assert report.count == 2**(n+1)-1 and report.peak >= 2**(n//2)
            print("  Matching count", report.count, "peak", report.peak, "minimum parities", n)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_model()
    wiring()
    full()
    limits()
    separation()
