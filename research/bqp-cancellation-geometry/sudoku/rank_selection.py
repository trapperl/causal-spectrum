"""Rank selection for pairs of binary affine factors. No solver changes.

Public functions accept the project's frozenset ANF convention.
A row (a, b) imposes parity(a & x) = b. Its factor vanishes there.
"""
from collections import deque
from dataclasses import dataclass


def rows_of(n, factors):
    if n < 0:
        raise ValueError("negative dimension")

    def row(f):
        if any(t < 0 or t.bit_count() > 1 or t.bit_length() > n for t in f):
            raise ValueError("non-affine factor or out of range")
        return (sum(f), int(0 in f))

    return tuple((row(a), row(b)) for a, b in factors)


def reduce_row(v, pivots):
    tag = 0
    while v:
        bit = v.bit_length()-1
        if bit not in pivots:
            break
        w, label = pivots[bit]
        v ^= w
        tag ^= label
    return v, tag


def basis(selected):
    pivots = {}
    for i, (a, _) in selected.items():
        v, tag = reduce_row(a, pivots)
        if v:
            pivots[v.bit_length()-1] = (v, tag ^ (1 << i))
    return pivots


def labels(mask):
    while mask:
        i = (mask & -mask).bit_length()-1
        mask ^= 1 << i
        yield i


def parity(a, x):
    return (a & x).bit_count() & 1


def solve(rows):
    pivots = {}
    for a, b in rows:
        v, tag = reduce_row(a, pivots)
        if v:
            pivots[v.bit_length()-1] = (v, b ^ tag)
        elif b ^ tag:
            return None
    x = 0
    for bit, (mask, b) in sorted(pivots.items()):
        x |= (b ^ parity(mask, x)) << bit
    return x


def exchange(rows, selected):
    """Shortest path of replacements, or all reachable names at termination."""
    pivots = basis(selected)
    assert len(pivots) == len(selected)
    prev = {i: None for i in range(len(rows)) if i not in selected}
    queue = deque(prev)
    while queue:
        i = queue.popleft()
        for row in rows[i]:
            rest, tag = reduce_row(row[0], pivots)
            if rest:
                path = [(i, row)]
                while prev[i] is not None:
                    i, row = prev[i]
                    path.append((i, row))
                return path[::-1], None
            for j in labels(tag):
                if j not in prev:
                    prev[j] = (i, row)
                    queue.append(j)
    return None, tuple(sorted(prev))


def select(rows):
    """One maximum independent selection and the deficient core."""
    chosen = {}
    while True:
        path, core = exchange(rows, chosen)
        if path is None:
            return chosen, core
        chosen.update(path)


def saturate(n, factors, x):
    """Given a witness, find some witness with maximum selected rank."""
    rows = rows_of(n, factors)
    if not 0 <= x < 1 << n:
        raise ValueError("out of range")
    chosen = {}
    for i, pair in enumerate(rows):
        row = next((v for v in pair if parity(v[0], x) == v[1]), None)
        if row is None:
            raise ValueError("expected a satisfying assignment")
        chosen[i] = row
    while True:
        pivots = basis(chosen)
        matched = {i: chosen[i] for i in labels(basis_names(pivots))}
        path, _ = exchange(rows, matched)
        if path is None:
            return x, chosen
        # Recompute labels in this basis, independent of row insertion order.
        table = basis(matched)
        touched = set()
        for i in chosen.keys()-matched.keys():
            rest, mask = reduce_row(chosen[i][0], table)
            assert not rest
            touched.update(labels(mask))
        last = max(j for j, (i, _) in enumerate(path)
                   if i not in matched or i in touched)
        chosen.update(path[last:])
        x = solve(chosen.values())
        assert x is not None and len(basis(chosen)) == len(pivots)+1


def basis_names(pivots):
    # The union of the transformation masks is exactly the retained set.
    names = 0
    for _, tag in pivots.values():
        names |= tag
    return names


@dataclass(frozen=True)
class Core:
    n: int
    names: tuple
    columns: tuple
    rows: tuple
    outside: tuple
    original_masks: tuple

    @property
    def deficit(self):
        return len(self.names)-len(self.columns)

    def lift(self, word):
        if not 0 <= word < 1 << len(self.columns):
            raise ValueError("out of range")
        if any(all(parity(a, word) != b for a, b in pair) for pair in self.rows):
            raise ValueError("invalid core assignment")
        x = sum(((word >> i) & 1) << j for i, j in enumerate(self.columns))
        pinned = [(a, parity(a, x)) for a in self.original_masks]
        result = solve(pinned+list(self.outside))
        assert result is not None
        return result


def compress(n, factors):
    rows = rows_of(n, factors)
    chosen, names = select(rows)
    inside = set(names)
    pivots = basis({i: chosen[i] for i in names if i in chosen})
    columns = tuple(sorted(pivots))

    def restrict(row):
        a, b = row
        return sum(((a >> j) & 1) << i for i, j in enumerate(columns)), b

    reduced = tuple(tuple(map(restrict, rows[i])) for i in names)
    return Core(n, names, columns, reduced,
                tuple(row for i, row in chosen.items() if i not in inside),
                tuple(a for i in names for a, b in rows[i]))


def determinant(rows):
    """Square matrix over GF(2), one integer mask per row."""
    return int(len(basis(dict(enumerate((a, 0) for a in rows)))) == len(rows))


def evaluate(core, choices, extra):
    """Boolean point evaluation. extra is a list of column masks completing M."""
    h, m = len(core.columns), len(core.rows)
    if len(extra) != m-h or not (0 <= choices < 1 << m) or any(
            not 0 <= a < 1 << m for a in extra):
        raise ValueError("bad dimensions")
    selected = [pair[(choices >> i) & 1] for i, pair in enumerate(core.rows)]
    mat = [a | sum(((z >> i) & 1) << (h+j) for j, z in enumerate(extra))
           for i, (a, _) in enumerate(selected)]
    if not determinant(mat):
        return 0
    for j in range(h, m):
        if determinant([(a & ~(1 << j)) | (selected[i][1] << j)
                        for i, a in enumerate(mat)]):
            return 0
    return 1


def selector_search(n, factors):
    """Complete reference algorithm. Only the last choice loop is exponential."""
    core = compress(n, factors)
    for choices in range(1 << len(core.rows)):
        selected = [pair[(choices >> i) & 1] for i, pair in enumerate(core.rows)]
        if len(basis(dict(enumerate(selected)))) != len(core.columns):
            continue
        word = solve(selected)
        if word is not None:
            return core.lift(word)
    return None


def affine(mask, b):
    return frozenset([1 << j for j in labels(mask)] + ([0] if b else []))


def compile_reduced(n, factors):
    """Use the existing exact compiler on the core. Lift the proof or witness."""
    from .universal_terms import compile_system

    core = compress(n, factors)
    system = tuple(tuple(affine(a, b) for a, b in pair) for pair in core.rows)
    x, terms = compile_system(len(core.columns), system)
    if x is not None:
        return core.lift(x), []

    # Express each reduced linear equation using original core masks.
    rows = [a for pair in core.rows for a, _ in pair]
    pivots = basis(dict(enumerate((a, 0) for a in rows)))

    def lift(eq):
        rest, tag = reduce_row(sum(eq), pivots)
        assert rest == 0
        a = 0
        for j in labels(tag):
            a ^= core.original_masks[j]
        return affine(a, int(0 in eq))

    assert all(not phase for _, phase, _ in terms)
    return None, [(core.names[i], phase, frozenset(map(lift, eqs)))
                  for i, phase, eqs in terms]
