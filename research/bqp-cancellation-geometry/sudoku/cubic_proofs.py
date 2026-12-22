"""Reusable degree-bounded binary deductions and a mod-three compiler.

ANF conventions are shared with predictive_compiler. A frozenset contains
squarefree monomial masks, with 0 representing the constant monomial.
"""
from collections import deque
from dataclasses import dataclass

from predictive_compiler import _product, ONE, ZERO


def variable(i):
    return frozenset([1 << i])


def times_bit(p, bit):
    out = set()
    for t in p:
        v = t | bit
        if v in out:
            out.remove(v)
        else:
            out.add(v)
    return frozenset(out)


def degree(p):
    return max((v.bit_count() for v in p), default=0)


@dataclass(frozen=True)
class Result:
    impossible: bool
    pivots: int
    multiplications: int
    steps: tuple


def closure(n, equations, limit=3, trace=False):
    """Complete search within the stated calculus. False means inconclusive.

    Each optional trace line starts with an axiom (bit zero) or a previous
    pivot times one bit, then XORs earlier pivot indices. Pivots with lower
    degree become eligible even when they arise by high-degree cancellation.
    """
    equations = tuple(equations)
    if n < 0 or limit < 0 or any(t < 0 or t.bit_length() > n or t.bit_count() > limit
                               for p in equations for t in p):
        raise ValueError("invalid monomial or degree budget")
    pivots, rows, pending, steps = {}, [], deque(), []

    def insert(p, start, bit):
        reductions = []
        while p:
            top = max(p, key=lambda v: (v.bit_count(), v))
            if top not in pivots:
                pivots[top] = len(rows)
                if trace:
                    steps.append((start, bit, tuple(reductions)))
                if top.bit_count() < limit:
                    pending.append(len(rows))
                rows.append(p)
                return
            idx = pivots[top]
            if trace:
                reductions.append(idx)
            p = p ^ rows[idx]

    for i, p in enumerate(equations):
        insert(p, i, 0)
        if 0 in pivots:
            break
    products = 0
    while pending and 0 not in pivots:
        j = pending.popleft()
        for i in range(n):
            bit = 1 << i
            products += 1
            insert(times_bit(rows[j], bit), j, bit)
            if 0 in pivots:
                break
    return Result(0 in pivots, len(rows), products, tuple(steps))


def verify(n, equations, steps, limit=3):
    """Independently replay a derivation of 1, without choosing pivots."""
    rows = []
    for start, bit, additions in steps:
        if bit:
            if not (0 <= start < len(rows) and bit > 0 and bit.bit_count() == 1
                    and bit.bit_length() <= n and degree(rows[start]) < limit):
                return False
            p = frozenset()
            for t in rows[start]:
                p ^= {t | bit}
        else:
            if not 0 <= start < len(equations):
                return False
            p = equations[start]
            if any(t < 0 or t.bit_length() > n or t.bit_count() > limit for t in p):
                return False
        for i in additions:
            if not 0 <= i < len(rows):
                return False
            p ^= rows[i]
        rows.append(p)
    return bool(rows) and rows[-1] == ONE


def triple_equations(triples):
    out = []
    for triple in triples:
        a, b, c = map(variable, triple)
        out.extend((ONE ^ a ^ b ^ c, _product(a, b)))
    return tuple(out)


def weights(n, triples):
    """F3 linear elimination with witnesses. Return lambda A=0, lambda 1=1."""
    pivots = {}
    for i, triple in enumerate(triples):
        if len(triple) != 3 or any(j < 0 or j >= n for j in triple):
            raise ValueError("expected zero-based triples")
        row = [0]*(n+1+len(triples))
        for j in triple:
            row[j] = (row[j]+1) % 3
        row[n] = row[n+1+i] = 1
        for j in range(n+1):
            if not row[j]:
                continue
            if j not in pivots:
                row = [(v*row[j]) % 3 for v in row]
                if j == n:
                    return tuple(row[n+1:])
                pivots[j] = row
                break
            row = [(v-row[j]*a) % 3 for v, a in zip(row, pivots[j])]
    return None


# A field element is a pair (a,b) denoting a+b*w, w^2=w+1.
UNIT = (ONE, ZERO)


def phase(x, e):
    return (UNIT, (ONE ^ x, x), (ONE, x))[e % 3]


def cross(z, t):
    a, b = z
    c, d = t
    bd = _product(b, d)
    return (_product(a, c) ^ bd, _product(a, d) ^ _product(b, c) ^ bd)


@dataclass(frozen=True)
class Extension:
    n: int
    multipliers: tuple
    definitions: tuple
    depth: int
    root: tuple

    def equations(self, triples):
        return triple_equations(triples) + tuple(
            variable(self.n+i) ^ p for i, p in enumerate(self.definitions))


def compile_mod3(n, triples):
    """Name balanced rectangle products, using only the explicit triples.

    Each new bit is defined by a quadratic on older bits. No constraints
    on original assignments are added. None means the mod-three test failed
    to refute, not that there is an assignment.
    """
    triples = tuple(tuple(t) for t in triples)
    if n < 0 or any(len(t) != 3 or any(j < 0 or j >= n for j in t) for t in triples):
        raise ValueError("expected zero-based triples")
    lam = weights(n, triples)
    if lam is None:
        return None
    active = [(t, e) for t, e in zip(triples, lam) if e]
    columns = sorted({j for t, _ in active for j in t})
    defs = []
    cache = {}

    def rectangle(i, j, a, b):
        key = i, j, a, b
        if key in cache:
            return cache[key]
        subs = []
        if j-i > 1:
            mid = (i+j)//2
            subs.append((rectangle(i, mid, a, b), rectangle(mid, j, a, b)))
        if b-a > 1:
            mid = (a+b)//2
            subs.append((rectangle(i, j, a, mid), rectangle(i, j, mid, b)))
        if not subs:
            triple, e = active[i]
            col = columns[a]
            result = phase(variable(col), e*triple.count(col)), 0
        else:
            # Both split directions are visited, only one defines this node.
            (u, du), (v, dv) = subs[0]
            if u == UNIT or v == UNIT:
                result = (v, dv) if u == UNIT else (u, du)
            else:
                k = n+len(defs)
                defs.extend(cross(u, v))
                result = (variable(k), variable(k+1)), 1+max(du, dv)
        cache[key] = result
        return result

    root, depth = rectangle(0, len(active), 0, len(columns))
    return Extension(n, lam, tuple(defs), depth, root)
