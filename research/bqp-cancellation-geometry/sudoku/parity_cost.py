"""Compile the masked graph from parity_cost.md. Use the rank_bridge format.

A graph has vertices 0..len(charges)-1. Give the endpoints of each edge
once. Bit masks name monomials. Each extra feature uses the zero set of
its support equations. No search for a hidden graph is performed here.
"""
from dataclasses import dataclass

from predictive_compiler import ONE, ZERO, _product


def variable(j):
    return frozenset([1 << j])


def majority(bits):
    """Binary polynomial of the three-input majority."""
    a, b, c = bits
    return frozenset([(1 << i) | (1 << j) for i, j in ((a, b), (a, c), (b, c))])


def mismatch_forms(raw, word):
    return tuple(variable(j) ^ (ONE if word >> i & 1 else ZERO)
                 for i, j in enumerate(raw))


@dataclass(frozen=True)
class Clause:
    vertex: int
    raw: tuple
    word: int
    selectors: tuple
    start: int


@dataclass(frozen=True)
class Instance:
    n: int
    failures: tuple
    clauses: tuple
    flags: tuple


def encode(edges, charges):
    """Build all forbidden local words and eliminate the last selector."""
    charges = tuple(charges)
    edges = tuple(edges)
    if any(x not in (0, 1) for x in charges):
        raise ValueError("expected binary charges")
    incident = [[] for _ in charges]
    for i, (a, b) in enumerate(edges):
        if a == b or not (0 <= a < len(charges) and 0 <= b < len(charges)):
            raise ValueError("invalid edge")
        incident[a].append(i)
        incident[b].append(i)
    if any(not 1 <= len(star) <= 3 for star in incident):
        raise ValueError("expected degrees one through three")
    n = 3*len(edges)
    failures, clauses, flags = [], [], []
    for v, star in enumerate(incident):
        raw = tuple(3*e+i for e in star for i in range(3))
        width = len(raw)
        flag = ONE if charges[v] else ZERO
        for j in range(0, width, 3):
            flag ^= majority(raw[j:j+3])
        flags.append(flag)
        for word in range(1 << width):
            parity = sum(((word >> j) & 7).bit_count() >= 2 for j in range(0, width, 3)) % 2
            if parity == charges[v]:
                continue
            selectors = tuple(variable(i) for i in range(n, n+width-1))
            n += width-1
            last = ONE
            for p in selectors:
                last ^= p
            selectors += (last,)
            clauses.append(Clause(v, raw, word, selectors, len(failures)))
            failures.extend(_product(y, ONE ^ diff)
                            for y, diff in zip(selectors, mismatch_forms(raw, word)))
    return Instance(n, tuple(failures), tuple(clauses), tuple(flags))


def compile_terms(instance):
    """Yield (check, phase, support) features. Coefficient one for each."""
    prefix = ZERO
    previous = 0
    for clause in instance.clauses:
        while previous < clause.vertex:
            prefix ^= instance.flags[previous]
            previous += 1
        equations = list(mismatch_forms(clause.raw, clause.word))
        for j, y in enumerate(clause.selectors):
            yield clause.start+j, prefix, frozenset(equations)
            equations.append(y)


def certificate(instance):
    """Check the parity promise and return the exact upper list."""
    total = ZERO
    for p in instance.flags:
        total ^= p
    if total != ONE:
        raise ValueError("the charge parity is even")
    return list(compile_terms(instance))
