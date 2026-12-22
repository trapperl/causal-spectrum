"""Finite controls for the two mask layers. No full asymptotic board generation."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product

from .global_pairs import gram_basis


def flow(p, n):
    """Test the views on a clique whose demands include shared variable terms."""
    edges = list(combinations(range(n), 2))
    stars = [[i for i, e in enumerate(edges) if u in e] for u in range(n)]
    pairs = list(combinations(range(n), 2))
    # Terms of x-1=0, with x the sum of n shares. Add the constant at row zero.
    # All possible edge labels define unique shares with total 1.
    true = {S: Counter() for S in pairs}
    for values in product(range(p), repeat=len(edges)):
        shares = [int(i == 0) for i in range(n)]
        for (u,v), y in zip(edges, values):
            shares[u] = (shares[u]+y) % p
            shares[v] = (shares[v]-y) % p
        assert sum(shares) % p == 1
        word = [tuple([shares[i]]+[values[e] for e in stars[i]]) for i in range(n)]
        for i, j in pairs:
            true[i,j][word[i], word[j]] += 1
    for (i,j), counts in true.items():
        # One outstanding free external edge per exposed row solves its sum.
        assert len(counts) == p**(2*n-3) and len(set(counts.values())) == 1
        for (a,b) in counts:
            assert a[1+stars[i].index(edges.index((i,j)))] == b[1+stars[j].index(edges.index((i,j)))]
            for v, w in ((i,a), (j,b)):
                net = sum((1 if v == edges[e][0] else -1)*y for e, y in zip(stars[v], w[1:]))
                assert (net-w[0]+int(v==0)) % p == 0
    print("Field", p, "complete views compared to local rule", len(pairs), "pairs of stars",
          p**len(edges), "global flows")


def impossible(p):
    """Exact Gram matrix of all single-star events on an inconsistent four-clique."""
    edges = list(combinations(range(4), 2))
    events = []
    for v in range(4):
        star = [i for i, e in enumerate(edges) if v in e]
        for word in product(range(p), repeat=3):
            if sum((1 if v == edges[e][0] else -1)*x for e, x in zip(star, word)) % p == int(v==0):
                events.append((v, dict(zip(star, word))))
    # Every star has p^2 assignments. Distinct compatible stars use p^3 possibilities.
    def joint(a,b):
        if a[0] == b[0]:
            return F(int(a == b), p**2)
        return F(int(all(a[1][e] == b[1][e] for e in a[1].keys() & b[1].keys())), p**3)
    m = [[joint(a,b) for a in events] for b in events]
    basis = gram_basis(m)
    assert basis is not None and len(basis) == 1+6*(p-1)+4*(p**2-1-3*(p-1))
    print("Field", p, "impossible constant demand", len(events), "events, PSD rank", len(basis))


def hidden_product():
    # xy=0, x and y each a sum of two shares. Each term's star sees one
    # share of each variable. Its view must be independent of the choice of
    # a satisfying secret. At this tiny size test single stars only.
    for p in (2,3):
        views = []
        for x,y in product(range(p), repeat=2):
            if x*y % p:
                continue
            laws = [Counter() for _ in range(4)]
            for a,b in product(range(p), repeat=2):
                local = list(product((a,(x-a)%p), (b,(y-b)%p)))
                charges = [u*v % p for u,v in local]
                for vals in product(range(p), repeat=3):
                    edges = dict(zip(combinations(range(3),2), vals))
                    for i in range(3):
                        residual = charges[i] - sum((1 if i == u else -1)*v
                                     for (u,w),v in edges.items() if i in (u,w))
                        edges[i,3] = residual % p
                    assert (sum(edges[i,3] for i in range(3))+charges[3]) % p == 0
                    for i in range(4):
                        laws[i][local[i], tuple(v for e,v in edges.items() if i in e)] += 1
            views.append(laws)
        assert all(law == views[0] for law in views)
        print("Field", p, "all four product views agree across", len(views), "satisfying secrets")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    flow(2, 5)
    flow(3, 4)
    impossible(2)
    impossible(3)
    hidden_product()
