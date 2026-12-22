"""Small exact checks of the proof mechanisms in combined_bound.md.

Run python -m sudoku.combined_checks from the parent directory.
Uses the standard library. This is not an implementation of the hierarchy.
"""
from collections import Counter
from itertools import combinations, product
from math import prod

EDGES = tuple(combinations(range(4), 2))
INC = tuple(tuple(e for e in EDGES if v in e) for v in range(4))
WORDS = tuple(product(range(2), repeat=4))
SUBSETS = [s for k in range(3) for s in combinations((1, 2, 3), k)]


def star(shares, edge, v):
    # Terms of (a0+a1)(b0+b1) at positions 00,01,10,11, over F2.
    a, b = shares[v // 2], shares[2 + v % 2]
    return (a, b) + tuple(edge[e] for e in INC[v])


def valid(t):
    return t[0] * t[1] == sum(t[2:]) % 2


def extend(view, x, y):
    # Prescribed star zero, one free share per secret.
    a, b = view[:2]
    shares = (a, x ^ a, b, y ^ b)
    edges = dict(zip(INC[0], view[2:], strict=True))
    edges[1, 2] = 0
    for v in (1, 2):
        edges[v, 3] = (shares[v//2]*shares[2 + v%2]) ^ edges[0, v] ^ edges[1, 2]
    stars = tuple(star(shares, edges, v) for v in range(4))
    assert stars[0] == view and all(map(valid, stars[:3]))
    assert valid(stars[3]) == (x*y == 0)
    return stars


def check_two_denominators():
    # Enumerate conditional local views of up to three K4 stars in total.
    cases = 0
    for view in product(range(2), repeat=5):
        if not valid(view):
            continue
        dyadic = {s: Counter() for s in SUBSETS}
        for shares in WORDS:
            for vals in product(range(2), repeat=6):
                edges = dict(zip(EDGES, vals, strict=True))
                stars = tuple(star(shares, edges, v) for v in range(4))
                if stars[0] != view:
                    continue
                for scope in SUBSETS:
                    if all(valid(stars[v]) for v in scope):
                        dyadic[scope][tuple(stars[v] for v in scope)] += 1
        tri = {s: Counter() for s in SUBSETS}
        for x, y in product(range(2), repeat=2):
            stars = extend(view, x, y)
            if not x*y:
                for scope in SUBSETS:
                    tri[scope][tuple(stars[v] for v in scope)] += 1
        masses = [sum(row.values()) for row in dyadic.values()]
        mass = max(masses)
        assert all(k > 0 and k & (k-1) == 0 for k in masses)
        # mass*u + 3*v = 1. Keep negative entries in signed integer arrays.
        u = 1 if mass % 3 == 1 else -1
        v = (1-mass*u)//3
        arrays = {}
        for s, row in dyadic.items():
            assert tri[s].keys() <= row.keys() and sum(tri[s].values()) == 3
            arrays[s] = {k: u*(mass//sum(row.values()))*n + v*tri[s][k]
                         for k, n in row.items()}
            assert sum(arrays[s].values()) == 1
            cases += 1
        for s, row in arrays.items():
            for j in range(len(s)):
                marginal = Counter()
                for key, val in row.items():
                    marginal[key[:j]+key[j+1:]] += val
                assert marginal == Counter(arrays[s[:j]+s[j+1:]])
    print(cases, 'conditional scope tables passed support, mass and projection checks')


def check_torus():
    # Directly check each small deletion and one defect translation per edge.
    m = 4
    vertices = tuple(product(range(m), repeat=3))
    adj = {v: set() for v in vertices}
    for v in vertices:
        for j in range(3):
            w = list(v)
            w[j] = (v[j]+1) % m
            w = tuple(w)
            adj[v].add(w)
            adj[w].add(v)
    n = 0
    for size in range(3):
        for deleted in combinations(vertices, size):
            remaining = set(vertices) - set(deleted)
            root = min(remaining)
            todo = [root]
            seen = {root}
            while todo:
                u = todo.pop()
                for v in (adj[u] & remaining) - seen:
                    seen.add(v)
                    todo.append(v)
            assert len(seen) > len(vertices)//2
            n += 1
    # Use the actual fixed orientation, moving a unit defect across
    # each edge both ways and checking the new divergence vector.
    edges = [(u, v) for u in vertices for v in sorted(adj[u])
             if any((b-a) % m == 1 for a, b in zip(u, v))]
    assert len(edges) == 3 * len(vertices)
    def divergence(flow, q):
        out = Counter()
        for (a, b), value in flow.items():
            out[a] += value
            out[b] -= value
        return {w: out[w] % q for w in vertices}

    for q in (2, 3):
        flow = {e: j % q for j, e in enumerate(edges)}
        before = divergence(flow, q)
        for u in vertices:
            for v in adj[u]:
                # D(y + path u->v) = b - e_v if Dy = b - e_u.
                changed = flow.copy()
                if (u, v) in flow:
                    changed[u, v] += 1
                else:
                    changed[v, u] -= 1
                after = divergence(changed, q)
                for w in vertices:
                    assert after[w] == (before[w]+int(w==u)-int(w==v)) % q
    print(n, 'torus deletion sets passed the majority test')


def check_gates():
    # Every prefix sum is determined by its inputs. Verify the outer
    # expansion and recovery of exact-one on all 3-share triples.
    count = 0
    for bits in product(range(2), repeat=9):
        blocks = [bits[i:i+3] for i in (0, 3, 6)]
        terms = [bits+(1,)] + [tuple(a*b for a in x for b in y)
                              for x, y in combinations(blocks, 2)]
        totals = []
        for row in terms:
            acc = 0
            for x in row:
                acc ^= x
            totals.append(acc)
        values = [sum(row) % 2 for row in blocks]
        assert totals[1:] == [prod(pair) for pair in combinations(values, 2)]
        assert (not any(totals)) == (sum(values) == 1)
        count += 1
    print(count, 'three-share words passed expansion and recovery checks')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    check_gates()
    check_two_denominators()
    check_torus()
