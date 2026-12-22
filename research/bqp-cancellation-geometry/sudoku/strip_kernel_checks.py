"""Controls against brute force, anonymous strip reconstruction, and random lifts."""
from itertools import combinations, product
from collections import Counter
from random import Random

from . import strip_kernel as sk, sparse_strip as ss, strip_probes as sp
from .strip_decision import strip_groups


def adjacency(n, edges):
    graph = [set() for _ in range(n)]
    for i, j in edges:
        graph[i].add(j)
        graph[j].add(i)
    return graph


def small():
    counts = Counter()
    for n in range(1, 7):
        pairs = list(combinations(range(n), 2))
        for mask in range(1 << len(pairs)):
            edges = [p for i, p in enumerate(pairs) if mask >> i & 1]
            status, result, r = sk.color(adjacency(n, edges), cap=6)
            counts[status] += 1
            if status == "sat":
                assert len(result) == n and all(result[i] != result[j] for i, j in edges)
            elif status == "unsat":
                assert not any(all(a[i] != a[j] for i, j in edges) for a in product(range(3), repeat=n))
            else:
                assert status == "unknown" and r is None
    print("All labeled graphs through six vertices", dict(counts))
    # Singular PSD matrix with a zero pivot before another positive pivot.
    assert sk.echelon([[1,1,1],[1,1,1],[1,1,2]])[1] == [0,2]
    assert sk.echelon([[0,1],[1,0]]) is None


def lift(positive, degree, copies, rng):
    half = degree//2
    n = 3*half if positive else degree+1
    edges = []
    for i, j in combinations(range(n), 2):
        if positive and i//half == j//half:
            continue
        for a, b in enumerate(rng.sample(range(copies), copies)):
            edges.append((copies*i+a, copies*j+b))
    return n*copies, edges


def anonymous(n, edges, rng, expected):
    g, _ = ss.compile_triples(sp.triples(n, edges))
    groups = list(strip_groups(g.palette, g.palette, g.color))
    options = sorted(set().union(*groups))
    rename = dict(zip(options, rng.sample(range(len(options)), len(options))))
    hidden = [[rename[x] for x in row] for row in groups]
    for row in hidden:
        rng.shuffle(row)
    rng.shuffle(hidden)
    status, assignment, info = sk.solve(hidden)
    assert status == expected
    if status == "sat":
        chosen = {x for x in options if rename[x] in assignment}
        assert len(chosen) == len(g.color)
        assert all(sum(x in chosen for x in row) == 1 for row in groups)
    print("Anonymous strip", n, "vertices", len(g.color), "holes", info)


def panels():
    rng = Random(592001)
    for positive in (False, True):
        n, edges = lift(positive, 16, 3, rng)
        expected = "sat" if positive else "unsat"
        if positive:
            assert sk.color(adjacency(n, edges), cap=1)[0] == "unknown"
        anonymous(n, edges, rng, expected)
    # A graph not colorable, but with a negative direction. No rejection.
    n, edges = 8, list(combinations(range(4),2)) + [(i,j) for i in (4,5) for j in (6,7)]
    assert sk.color(adjacency(n, edges))[0] == "unknown"
    print("Indefinite and cap controls abstained")
    for positive in (False, True):
        stats = Counter()
        for _ in range(12):
            n, edges = lift(positive, 16, 5, rng)
            status, colors, r = sk.color(adjacency(n, edges))
            stats[status, r] += 1
            assert not (positive and status == "unsat")
            if status == "sat":
                assert all(colors[i] != colors[j] for i,j in edges)
        print("Graph only", n, "vertices", dict(stats))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    small()
    panels()
