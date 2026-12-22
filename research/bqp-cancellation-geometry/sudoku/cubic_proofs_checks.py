"""Checks for cubic_proofs.md. Run as python -B -m sudoku.cubic_proofs_checks."""
from collections import deque
from itertools import combinations, combinations_with_replacement, product
from random import Random

from predictive_compiler import _basis, _product, _simplify
from .cubic_proofs import (ONE, ZERO, closure, compile_mod3, cross, degree, phase,
                           times_bit, triple_equations, variable, verify)
from .rank_selection import compress
from .selector_width import factors, route, split


def run(n, eq, limit=3):
    out = closure(n, eq, limit, trace=True)
    if out.impossible:
        assert verify(n, eq, out.steps, limit)
        assert not verify(n, eq, out.steps[:-1], limit)
    return out


def routed():
    rng = Random(318)
    for name, g in (("pin", []), ("and", [("and", 0, 1)]), ("or", [("or", 0, 1)])):
        inst = route(split(2 if g else 1, g))
        ff = factors(inst.pairs)
        eq = [_product(a, b) for a, b in ff]
        live, _, rest, no = _simplify((1 << inst.n)-1, ZERO, set(eq))
        assert not no and live and rest
        assert not run(inst.n, eq, 2).impossible
        out = run(inst.n, eq)
        assert out.impossible
        print(name, inst.n, "bits,", len(eq), "checks,", out.pivots, "proof lines")
        if not g:
            core = compress(inst.n, ff)
            from .rank_selection import affine
            reduced = [_product(affine(*a), affine(*b)) for a, b in core.rows]
            assert run(len(core.columns), reduced).impossible
            assert not run(len(core.columns), reduced, 2).impossible
            # Invertible affine mixing and invertible row operations.
            trans = [variable(i) for i in range(inst.n)]
            for _ in range(25):
                i, j = rng.sample(range(inst.n), 2)
                trans[i] ^= trans[j]
                if rng.randrange(2):
                    trans[i] ^= ONE

            def image(form):
                p = ZERO
                for t in form:
                    p ^= trans[t.bit_length()-1] if t else ONE
                return p

            mixed = [_product(image(a), image(b)) for a, b in ff]
            for _ in range(60):
                i, j = rng.sample(range(len(mixed)), 2)
                mixed[i] ^= mixed[j]
            rng.shuffle(mixed)
            assert not run(inst.n, mixed, 2).impossible
            assert run(inst.n, mixed).impossible
    gates = [("and", 0, 1), ("or", 2, 3), ("or", 1, 2), ("and", 4, 5)]
    bare = split(3, gates)
    eq = [_product(a, b) for a, b in factors(bare.pairs)]
    assert run(bare.n, eq).impossible


def static_test():
    # Nodes in heap order with root 1. Search a superset of all moves
    # from a single expanded proof with the given support cap.
    for h in range(1, 5):
        first = 1 << h
        moves = [(0, 1 << j) for j in range(first, 2*first)]
        for j in range(1, first):
            t, p, q = 1 << j, 1 << (2*j), 1 << (2*j+1)
            moves.extend([(p | q, p | t), (t, p | t)])
        moves += [(b, a) for a, b in moves]
        seen, queue = {0}, deque([0])
        while queue:
            current = queue.popleft()
            assert not current & 2
            for a, b in moves:
                if current & a != a:
                    continue
                # An overlapping multiplier can retain any part of a.
                keep = a
                while True:
                    nxt = (current ^ a) | keep | b
                    if nxt.bit_count() <= h and nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
                    if not keep:
                        break
                    keep = (keep-1) & a
        print("AND height", h, "reachable supports at cap h", len(seen))


def brute_closure():
    # Slow repeated batch elimination, independent of the work queue.
    rng = Random(4007)
    for _ in range(120):
        n = rng.randrange(1, 6)
        eq = []
        for _ in range(rng.randrange(1, 11)):
            eq.append(frozenset(t for t in range(1 << n)
                                if t.bit_count() <= 2 and rng.randrange(2)))
        for limit in (2, 3):
            rows = _basis(eq)
            while True:
                new = _basis(list(rows.values()) + [
                    times_bit(p, 1 << i) for p in rows.values() if degree(p) < limit
                    for i in range(n)])
                if len(new) == len(rows):
                    break
                rows = new
            result = run(n, eq, limit)
            assert result.impossible == (0 in rows)
            if not result.impossible:
                assert len(new) == result.pivots
            if result.impossible:
                assert not any(all(sum((x & t) == t for t in p) % 2 == 0 for p in eq)
                               for x in range(1 << n))
    print("240 comparisons with repeated batch elimination")


def value(poly, x):
    return sum((x & t) == t for t in poly) % 2


def mod_three():
    n = 3
    options = tuple(combinations_with_replacement(range(n), 3))
    compiled = misses = 0
    for mask in range(1 << len(options)):
        ts = [t for i, t in enumerate(options) if mask >> i & 1]
        ex = compile_mod3(n, ts)
        consistent = any(all(sum(x[j] for j in t) % 3 == 1 for t in ts)
                         for x in product(range(3), repeat=n))
        assert consistent == (ex is None)
        sat = any(all(sum(x[j] for j in t) == 1 for t in ts)
                  for x in product(range(2), repeat=n))
        assert run(n, triple_equations(ts)).impossible == (not sat)
        misses += not sat and ex is None
        if ex:
            compiled += 1
            assert sum(ex.multipliers) % 3 == 1
            assert all(sum(e*t.count(j) for e, t in zip(ex.multipliers, ts)) % 3 == 0
                       for j in range(n))
            assert run(n+len(ex.definitions), ex.equations(ts)).impossible
    print("1024 triple systems,", compiled, "compiled F3 contradictions,", misses, "misses")
    # Larger cases include nontrivial rectangular trees, both weights,
    # repeated indices, and row and column counts that are not powers of two.
    for n, ts in [(4, list(combinations(range(4), 3))),
                  (5, [(0, 1, 3), (1, 2, 3), (2, 3, 4), (0, 2, 4), (1, 2, 4),
                       (0, 1, 2), (0, 3, 4), (1, 3, 4)])]:
        ex = compile_mod3(n, ts)
        assert ex and ex.depth >= 2
        assert run(n+len(ex.definitions), ex.equations(ts)).impossible
        for x in range(1 << n):
            word = x
            for j, p in enumerate(ex.definitions, n):
                assert degree(p) <= 2 and all(t < 1 << j for t in p)
                word |= value(p, word) << j
            assert tuple(value(p, word) for p in ex.root) == (1, 0)
        print("rectangle", n, "inputs,", len(ex.definitions), "named bits, depth", ex.depth)

    # Verify both factorizations in a generic 2 x 2 grid via cubic closure.
    next_bit, eq = 8, []
    def define(u, v):
        nonlocal next_bit
        out = variable(next_bit), variable(next_bit+1)
        next_bit += 2
        eq.extend(x ^ y for x, y in zip(out, cross(u, v)))
        return out
    a, b, c, d = [(variable(i), variable(i+1)) for i in range(0, 8, 2)]
    left = define(define(a, b), define(c, d))
    right = define(define(a, c), define(b, d))
    def consequence(equations, n, targets):
        # Require actual derivability, not a refutation under extra pins.
        rows = _basis(equations)
        while True:
            new = _basis(list(rows.values()) + [
                times_bit(p, 1 << i) for p in rows.values() if degree(p) < 3
                for i in range(n)])
            if len(new) == len(rows):
                break
            rows = new
        assert len(_basis(list(rows.values())+targets)) == len(rows)
        assert 0 not in rows

    consequence(eq, next_bit, [x ^ y for x, y in zip(left, right)])
    for t in product(range(3), repeat=3):
        if len(set(t)) == 1:
            continue  # Already linearly impossible.
        for e in (1, 2):
            next_bit, eq = 3, list(triple_equations([t]))
            u, v, z = [phase(variable(j), e) for j in t]
            actual = define(u, define(v, z))
            expected = phase(ONE, e)
            consequence(eq, next_bit, [x ^ y for x, y in zip(actual, expected)])
    for e in range(3):
        for k in range(3):
            x = variable(0)
            assert cross(phase(x, e), phase(x, k)) == phase(x, e+k)


if __name__ == "__main__":
    routed()
    static_test()
    brute_closure()
    mod_three()
