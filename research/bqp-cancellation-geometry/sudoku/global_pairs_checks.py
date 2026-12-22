"""Exact tests of projection, a four-star obstruction, and the Sudoku lift."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from random import Random
from functools import lru_cache

from . import global_pairs as gp, sparse_strip, strip_decision


def matrix(atoms):
    k = len(atoms[0][1])+1
    return [[sum(w for w, x in atoms if (not i or x[i-1]) and (not j or x[j-1]))
             for j in range(k)] for i in range(k)]


def controls():
    rng = Random(75621)
    outcomes = Counter()
    for _ in range(200):
        n = rng.randrange(2, 8)
        words = sorted({tuple(rng.choices((0, 1), k=n)) for _ in range(rng.randrange(1, 12))})
        weights = [rng.randrange(1, 10) for x in words]
        atoms = [(F(w, sum(weights)), x) for w, x in zip(weights, words)]
        m = matrix(atoms)
        status, ans = gp.reconstruct(m)
        assert status != "inconsistent"
        if status == "realized":
            assert matrix(ans) == m and sorted(ans) == sorted(atoms)
        outcomes[status] += 1
    print("200 known laws", dict(outcomes))
    # No unique labels in the input. Overlapping coded implications split the law.
    for d in (2, 4, 5):
        words = [tuple(int(x >= i) for i in range(1, 2**d)) for x in range(2**d)]
        m = matrix([(F(1, len(words)), x) for x in words])
        status, ans = gp.reconstruct(m)
        assert status == "realized" and len(ans) == len(words)
    print("Recovered threshold laws through 31 variables and 32 atoms")
    # The last bit occurs on both sides in both polarities. It lies in
    # the span as the sum of the two singleton flags. Projection is needed.
    words = [(0,1,0,1), (0,0,0,0), (1,0,1,1), (1,0,0,0)]
    law = [(F(1,4), x) for x in words]
    m = matrix(law)
    left, right = gp.split(m)
    assert left == matrix(law[:2]) and right == matrix(law[2:])
    status, ans = gp.reconstruct(m)
    assert status == "realized" and sorted(ans) == sorted(law)
    print("Nontrivial Gram projection recovered both conditional laws")
    # PSD but nonrealizable. Sum of three bits would have to be 3/2 almost surely.
    m = [[F(1) if i == j == 0 else F(1,2) if i*j == 0 or i == j else F(1,8)
          for i in range(4)] for j in range(4)]
    assert gp.check(m) == 3 and gp.reconstruct(m)[0] == "unknown"
    # A simultaneous exclusion inconsistent with implication.
    bad = [[F(1), F(1,2), F(1,4), F(1,4)],
           [F(1,2), F(1,2), F(1,4), 0],
           [F(1,4), F(1,4), F(1,4), F(1,16)],
           [F(1,4), 0, F(1,16), F(1,4)]]
    assert gp.check(bad) and gp.reconstruct(bad)[0] == "inconsistent"
    assert gp.pair_lp(4, list(combinations(range(4), 3)))[0] == "infeasible"
    print("PSD contradiction, abstention and exact LP refutation controls passed")


def star_example(odd, large=False):
    """A cubic graph with a prescribed parity at each vertex."""
    n = 10 if large else 4
    if large:
        pairs = list(combinations(range(5), 2))
        edges = [(i,j) for i,j in combinations(range(n), 2) if not set(pairs[i]) & set(pairs[j])]
    else:
        edges = list(combinations(range(4), 2))
    incident = [[j for j, e in enumerate(edges) if i in e] for i in range(n)]
    charges = (int(odd),) + (0,)*(n-1)
    words = [[x for x in product(range(2), repeat=3) if sum(x)%2 == b] for b in charges]
    base = 4*n
    zero = base+2*len(edges)
    size = zero+2
    rows = [(zero, zero, zero+1)] + [(base+2*j, base+2*j+1, zero) for j in range(len(edges))]
    for v in range(n):
        for k, j in enumerate(incident[v]):
            for b in (0, 1):
                a, c = [4*v+i for i, x in enumerate(words[v]) if x[k] == b]
                rows.append((a, c, base+2*j+(1-b)))

    def evaluate(x, i):
        if i < base:
            v, j = divmod(i, 4)
            return int(tuple(x[e] for e in incident[v]) == words[v][j])
        if i < zero:
            return int(x[(i-base)//2] == i%2)
        return i-zero

    completions = []
    for x in product(range(2), repeat=len(edges)):
        if all(sum(x[e] for e in incident[v])%2 == charges[v] for v in range(n)):
            y = tuple(evaluate(x, i) for i in range(size))
            assert all(sum(y[i] for i in row) == 1 for row in rows)
            completions.append(y)
    assert len(completions) == (0 if odd else 2**(len(edges)-n+1))
    owner = [i//4 for i in range(base)] + [e[0] for e in edges for _ in range(2)] + [0, 0]

    @lru_cache(None)
    def samples(need):
        # Enumerate only the edges in the observed stars.
        touched = sorted({i for v in need for i in incident[v]})
        result = []
        for values in product(range(2), repeat=len(touched)):
            x = dict(zip(touched, values))
            if all(sum(x[e] for e in incident[v])%2 == charges[v] for v in need):
                result.append({i: evaluate(x, i) for i in range(size) if owner[i] in need})
        return result

    tables = {}
    for d in range(4):
        for scope in combinations(range(size), d):
            need = frozenset(owner[i] for i in scope)
            counts = Counter(tuple(y[i] for i in scope) for y in samples(need))
            total = sum(counts.values())
            table = {x: F(w, total) for x, w in counts.items()}
            for j in range(d):
                marginal = Counter()
                for x, w in table.items():
                    marginal[x[:j]+x[j+1:]] += w
                assert marginal == tables[scope[:j]+scope[j+1:]]
            tables[scope] = table
    for row in rows:
        scope = tuple(sorted(set(row)))
        assert all(sum(x[scope.index(i)] for i in row) == 1 for x in tables[scope])

    def moment(*indices):
        scope = tuple(sorted({i-1 for i in indices if i}))
        return tables[scope].get((1,)*len(scope), F(0))
    m = [[moment(i, j) for j in range(size+1)] for i in range(size+1)]
    assert gp.check(m) == len(edges)+1
    assert all(sum(m[i+1][j] for i in row) == m[0][j] for row in rows for j in range(size+1))
    if completions:
        assert m == matrix([(F(1,len(completions)), x) for x in completions])
    # Every occurrence in the strip has the same literal as its source or the complement.
    graph, names = sparse_strip.compile_triples(rows)
    groups = list(strip_decision.strip_groups(graph.palette, graph.palette, graph.color))
    labels, rules = strip_decision.contract(groups)
    ids = {key: labels[i, j, 1] for key, (i, j) in zip(names, graph.source, strict=True)}
    assert len({abs(v) for v in ids.values()}) == size
    assert set(map(abs, labels.values())) == set(map(abs, ids.values()))
    assert set(rules) == {tuple(sorted(ids[i] for i in row)) for row in rows}
    # Replay every original equation against all independent columns of the shared table.
    signed = {}
    for i, lit in ids.items():
        signed[lit] = m[i+1]
        signed[-lit] = [x-y for x, y in zip(m[0], m[i+1])]
    for row in groups:
        assert all(sum(signed[labels[x]][j] for x in row) == m[0][j] for j in range(size+1))
    verdict = gp.reconstruct(m, rows)[0]
    assert verdict == ('inconsistent' if odd and not large else 'unknown')
    print(n, 'vertices', 'Odd' if odd else "Even", "charge: laws", len(tables), "rank", gp.check(m),
          "holes", len(graph.color), "placement indicators", len(labels),
          "completions", len(completions), "extractor", verdict)
    assert gp.pair_lp(size, rows)[0] == "table"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    controls()
    star_example(False)
    star_example(True)
    star_example(True, large=True)
