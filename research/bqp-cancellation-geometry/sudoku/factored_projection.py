"""Exact existential elimination on products of affine clauses over GF(2).

An affine form is an integer with constant in bit 0 and variables in bits
1 through n. A clause is an OR of the forms (one must evaluate to 1).
The conjunction of the clauses remains factored. No Fourier expansion.
"""

from itertools import combinations


def canonical(clause):
    """Canonical equations for the failure flat. None means always true."""
    pivots = {}
    for v in clause:
        if not isinstance(v, int) or v < 0:
            raise ValueError("expected a nonnegative integer form")
        while v:
            i = v.bit_length() - 1
            if i == 0:
                return None
            if i not in pivots:
                pivots[i] = v
                break
            v ^= pivots[i]
    for i in sorted(pivots):
        for j in pivots:
            if j > i and (pivots[j] >> i) & 1:
                pivots[j] ^= pivots[i]
    return tuple(pivots[i] for i in sorted(pivots))


def normalize(clauses):
    # Sorting keeps equal rows adjacent without a hash table for long clause keys.
    rows = sorted(c for clause in clauses if (c := canonical(clause)) is not None)
    if rows and not rows[0]:
        return ((),)
    return tuple(c for i, c in enumerate(rows) if not i or c != rows[i-1])


def project(clauses, bit):
    """Return projected clauses, reconstruction rules and number of pair joins."""
    kept, requests = [], []
    for clause in clauses:
        pivot = next((v for v in clause if v & bit), None)
        if pivot is None:
            kept.append(clause)
            continue
        guard = tuple(v ^ pivot if v & bit else v for v in clause if v != pivot)
        requests.append((guard, pivot ^ bit ^ 1))
    joins = 0
    for (g, a), (h, b) in combinations(requests, 2):
        joins += 1
        kept.append(g + h + (1 ^ a ^ b,))
    return normalize(kept), requests, joins


def value(form, word):
    return (form & (1 | (word << 1))).bit_count() & 1


def solve(n, clauses, order=None):
    """Return (one integer witness or None, (factors, pair joins) per step)."""
    order = tuple(range(n) if order is None else order)
    if sorted(order) != list(range(n)):
        raise ValueError("expected a permutation of the variables")
    clauses = normalize(clauses)
    if any(v >> (n+1) for row in clauses for v in row):
        raise ValueError("variable outside declared range")
    history, stats = [], []
    for index in order:
        if clauses == ((),) or not clauses:
            break
        size = len(clauses)
        clauses, requests, joins = project(clauses, 2 << index)
        stats.append((size, joins))
        history.append((index, requests))
    if clauses == ((),):
        return None, stats
    assert not clauses
    word = 0
    for index, requests in reversed(history):
        for guard, expr in requests:
            if not any(value(v, word) for v in guard):
                word |= value(expr, word) << index
                break
    return word, stats


def exact_one(triples):
    """Zero-based positions. E(x,y,z) iff x+y+z is odd and xy=0."""
    for i, j, k in triples:
        x, y, z = 2 << i, 2 << j, 2 << k
        yield (x ^ y ^ z,)
        yield (1 ^ x, 1 ^ y)
