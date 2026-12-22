"""Two separate linear witnesses per pin, with an explicit lift to strip candidates."""
from fractions import Fraction
from itertools import combinations, product

from .sparse_strip import compile_triples
from .strip_decision import contract, strip_groups, solve


def triples(n, edges):
    for h in range(2):
        for v in range(n):
            yield tuple((h, v, c) for c in range(3))
        for u, v in edges:
            for c in range(3):
                yield ((h, u, c), (h, v, c), (2, u, v, c))


def witness(n, edges, v, color, integral):
    # Pin vertex v to color in both copies. A neighbor can have negative
    # slack in the unrestricted integer check, never in the fractional one.
    values = {}
    for i in range(n):
        for c in range(3):
            if i == v:
                value = int(c == color)
            elif integral:
                value = int(c == (color+1) % 3)
            else:
                value = Fraction(int(c != color), 2)
            for h in range(2):
                values[h, i, c] = value
    for i, j in edges:
        for c in range(3):
            values[2, i, j, c] = 1 - values[0, i, c] - values[0, j, c]
    return values


def check(n, edges, feasible):
    clauses = list(triples(n, edges))
    g, names = compile_triples(clauses)
    groups = list(strip_groups(g.palette, g.palette, g.color))
    labels, rules = contract(groups)
    assert len(rules) == len(clauses)
    sources = {name: labels[i, j, 1] for name, (i, j) in zip(names, g.source, strict=True)}
    assert len({abs(v) for v in sources.values()}) == len(names)
    for integral in (False, True):
        seen = set()
        for v, color in product(range(n), range(3)):
            w = witness(n, edges, v, color, integral)
            assert all(sum(w[t] for t in row) == 1 for row in clauses)
            base = {abs(s): w[t] if s > 0 else 1-w[t] for t, s in sources.items()}
            lift = {x: base[abs(s)] if s > 0 else 1-base[abs(s)] for x, s in labels.items()}
            assert all(sum(lift[t] for t in row) == 1 for row in groups)
            assert all((type(x) is int if integral else 0 <= x <= 1) for x in lift.values())
            seen.update((x, y) for x, y in lift.items() if y in (0, 1))
        assert len(seen) == 2*len(labels)
    status, _, info = solve(groups, max_packing=None)
    assert status == ("sat" if feasible else "unsat") and not info["private"]
    print(n, "vertices", len(edges), "edges", len(clauses), "triples",
          len(labels), "candidate indicators, both pins pass both linear tests,", status)


def face(n, edges, fixed):
    # fixed maps vertices to nonempty sets of allowed colors. When two
    # neighboring vertices have the same two colors, correlate them oppositely.
    allowed = [fixed.get(i, (0, 1, 2)) for i in range(n)]
    pairs = [(i, j) for i, j in edges if len(allowed[i]) == 2 and allowed[i] == allowed[j]]
    assert len(pairs) <= 1
    values = []
    for t in range(6):
        colors = [a[t % len(a)] for a in allowed]
        if pairs:
            i, j = pairs[0]
            colors[j] = allowed[j][1-t % 2]
        w = {(h, i, c): int(colors[i] == c)
             for h, i, c in product(range(2), range(n), range(3))}
        for i, j in edges:
            for c in range(3):
                w[2, i, j, c] = 1 - w[0, i, c] - w[0, j, c]
        values.append(w)
    return values


def exchange(n, edges):
    clauses = list(triples(n, edges))
    vertices = set(range(n))
    neighbors = [{u for u in vertices if (min(u,v), max(u,v)) in edges} for v in range(n)]
    assert all(not neighbors[i] & neighbors[j] for i, j in edges)
    cases = []
    for c in range(3):
        other = tuple(k for k in range(3) if k != c)
        for v in vertices:
            cases.append({v: (c,), **{i: other for i in neighbors[v]}})
        for i, j in edges:
            cases.append({i: other, j: other})
    pins = set()
    for fixed in cases:
        ws = face(n, edges, fixed)
        for w in ws:
            assert all(sum(w[x] for x in row) == 1 for row in clauses)
        for x in ws[0]:
            vals = [w[x] for w in ws]
            avg = Fraction(sum(vals), len(vals))
            assert 0 <= avg <= 1
            if avg in (0, 1):
                assert set(vals) == {avg}
                pins.add((x, avg))
    assert len(pins) == 2*len(ws[0])
    print("Joint linear exchange certificates", n, "vertices", len(edges), "edges,", len(pins), "pins")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check(3, list(combinations(range(3), 2)), True)
    check(4, list(combinations(range(4), 2)), False)
    cycle = [(i, (i+1) % 5) for i in range(5)]
    mycielski = cycle + [(i, 5+j) for a, b in cycle for i, j in ((a,b), (b,a))]
    mycielski += [(i, 10) for i in range(5, 10)]
    assert not any(all(row[i] != row[j] for i, j in mycielski)
                   for row in product(range(3), repeat=11))
    exchange(11, [tuple(sorted(e)) for e in mycielski])
    exchange(5, [tuple(sorted(e)) for e in cycle])
