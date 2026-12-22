"""Positive exact-one triples to ordinary Sudoku, without a satisfying assignment.

Colors and graph indices are zero-based. Sudoku symbols are one-based.
The graph is compact. Call board() only for small examples (q**4 entries).
"""
from collections import defaultdict
from itertools import permutations
from . import bands, profile_solver, unique_family


class Wiring(unique_family.Graph):
    """Reuse the twin paths and splitters, retaining only incidence, never colors."""

    def edge(self, l, r, c):
        if (l, r) in self.color:
            raise ValueError("parallel edges")
        self.color[l, r] = None

    def connect(self, port, target):
        v, on, off = target
        # Inherited methods take a sample bit to annotate edges. Our edge()
        # discards every annotation. No branch of the routing uses that bit.
        if set(port[1:]) != {on, off}:
            z, = {on, off} - set(port[1:])
            first, second = self.split(port, z, False)
            if set(first[1:]) != {on, off}:
                first, second = second, first
            port = first
            u, t, f = second
            self.tether(u, t, f, t)
        self.wire(port, v, on, off, False)


def compile_triples(clauses):
    """Return graph and sorted variable names, in source-edge order."""
    g = Wiring()
    needs = defaultdict(list)
    for x, y, z in clauses:
        a = g.node(0, 1, 2)
        b = g.node(0, 1, 2)
        g.edge(a, b, None)
        g.edge(b, a, None)
        needs[x].append((a, 0, 1))
        needs[y].extend(((a, 0, 2), (b, 1, 2)))
        needs[z].append((b, 1, 0))
    names = tuple(sorted(needs))
    for name in names:
        u = g.node(0, 1)
        g.edge(u, u, None)
        g.source.append((u, u))
        port = (u, 0, 1)
        for target in needs[name][:-1]:
            z, = {0, 1, 2} - set(port[1:])
            out, port = g.split(port, z, False)
            g.connect(out, target)
        g.connect(port, needs[name][-1])
    return g, names


def latin(g):
    """Prescribe each missing palette by filling the complement with matchings."""
    palettes = list(g.palette) + [()] * 10
    q = len(palettes)
    square = [[None] * q for _ in range(q)]
    for i, j in g.color:
        square[i][j] = -1
    for color in range(q):
        active = [i for i, p in enumerate(palettes) if color not in p]
        adj = [[k for k, j in enumerate(active) if square[i][j] is None]
               for i in active]
        for i, k in zip(active, bands.matching(adj), strict=True):
            square[i][active[k]] = color
    if any(None in row for row in square):
        raise ArithmeticError("unfilled complement")
    return square


def board(square):
    """Flat ordinary Sudoku from a partial Latin square with -1 for blanks."""
    q = len(square)
    n = q*q
    for i in range(n):
        for j in range(n):
            if i < q and j % q == 0:
                t = square[i][j//q]
                yield 0 if t == -1 else 1 + q*t
            else:
                yield 1 + ((i % q)*q + i//q + j) % n


def extract(square):
    """Compute row and column domains from the partial Latin strip alone."""
    q = len(square)
    all_colors = set(range(q))

    def missing(line):
        known = [x for x in line if x != -1]
        if len(line) != q or len(known) != len(set(known)) or not set(known) <= all_colors:
            raise ValueError("invalid Latin strip")
        return all_colors - set(known)

    rows = [missing(line) for line in square]
    cols = [missing(line) for line in zip(*square)]
    return {(i, j): rows[i] & cols[j] for i in range(q)
            for j in range(q) if square[i][j] == -1}


def project(square, transpose=False):
    """Compile local permutations to remaining unit masks, as in profiles.md."""
    if transpose:
        square = list(zip(*square))
    domains = extract(square)
    grouped = defaultdict(list)
    for i, j in domains:
        grouped[i].append(j)
    index = {}
    lists = []
    for i, neighbors in sorted(grouped.items()):
        missing = set(range(len(square))) - set(square[i])
        if len(missing) > 3:
            raise ValueError("outside the three-hole restriction")
        options = []
        for perm in permutations(sorted(missing)):
            if all(c in domains[i, j] for j, c in zip(neighbors, perm)):
                mask = 0
                for j, c in zip(neighbors, perm):
                    mask |= 1 << index.setdefault((j, c), len(index))
                options.append(mask)
        lists.append(options)
    holes = len(domains)
    # A missing (column, color) never seen in any option is a contradiction.
    if len(index) < holes:
        lists.append([])
    return lists, (1 << holes) - 1


def count(square, transpose=False, limit=4096):
    """Return an exact trellis report, with count None for budget overflow."""
    return profile_solver.select(*project(square, transpose), limit)
