"""Shared Boolean marginals for positive exact-one groups, and exact reconstruction.

Labels 0..n-1 in groups. Moment matrix index 0 is constant, variable i uses i+1.
A rejected table need not imply an impossible input. Only 'infeasible' from
pair_lp (with no extra pins), or a separate proof, rejects a whole problem.
"""
from fractions import Fraction as F
from math import lcm
from .strip_kernel import echelon


def pair_lp(n, groups, *, seconds=None):
    """Verified feasible LP point or verified linear contradiction. No PSD imposed."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, hstack

    groups = [tuple(row) for row in groups]
    if {i for row in groups for i in row} != set(range(n)):
        raise ValueError("each variable must occur, numbered from zero")

    def index(i, j):
        i, j = sorted((i, j))
        return j*(j+1)//2+i

    rows = [[(0, 1)]]
    for i in range(1, n+1):
        rows.append([(index(i, i), 1), (index(0, i), -1)])
    for row in groups:
        for j in range(n+1):
            rows.append([(index(i+1, j), 1) for i in row] + [(index(0, j), -1)])
    # Propagate zeroes by exact-one support. Within a row, selecting an
    # option excludes its other positions. An unsupported product is zero.
    from . import partners
    live = (1 << n)-1
    units = [sum(1 << i for i in row) for row in groups if len(set(row)) == len(row)]
    masks = {1 << i: live for i in range(n)}
    for unit in units:
        for bit in partners.bitlist(unit):
            masks[bit] &= ~unit | bit
    if all(units) and units:
        supported, masks = partners.filter_pairs(live, units, masks)
        if supported:
            for i in range(n):
                for j in range(i, n):
                    if not (masks[1 << i] >> j) & 1:
                        rows.append([(index(i+1, j+1), 1)])
    size = index(n, n)+1
    entries = [(v, r, col) for r, row in enumerate(rows) for col, v in row]
    vals, rr, cc = zip(*entries)
    a = coo_matrix((vals, (rr, cc)), shape=(len(rows), size)).tocsr()
    b = np.zeros(len(rows))
    b[0] = 1
    # Phase I. A nonzero optimum needs an exact separating linear combination.
    model = hstack((a, b[:, None]))
    options = {} if seconds is None else {"time_limit": seconds}
    result = linprog(np.r_[np.zeros(size), 1], A_eq=model, b_eq=b, method="highs", options=options)
    if not result.success:
        return "unknown", None
    for bound in (1000, 10**6):
        if result.x[-1] > 0.5:
            y = [F(float(v)).limit_denominator(bound) for v in result.eqlin.marginals]
            total = [F(0)]*size
            for row, weight in zip(rows, y, strict=True):
                if weight:
                    for col, v in row:
                        total[col] += weight*v
            if y[0] > 0 and max(total) <= 0:
                return "infeasible", y
        else:
            x = [F(float(v)).limit_denominator(bound) for v in result.x[:-1]]
            if min(x) >= 0 and x[0] == 1 and all(
                    sum(x[col]*v for col, v in row) == 0 for row in rows[1:]):
                return "table", [[x[index(i, j)] for j in range(n+1)] for i in range(n+1)]
    return "unknown", None


def gram_basis(m):
    """Principal basis in a positive semidefinite rational matrix, or None."""
    den = lcm(*(x.denominator for row in m for x in row))
    state = echelon([[int(v*den) for v in row] for row in m])
    return None if state is None else state[1]


def check(m):
    """Return rank, zero on failure. Accept unnormalized positive-mass branches."""
    mass = m[0][0]
    if mass <= 0:
        return 0
    for i, row in enumerate(m):
        if row[i] != row[0]:
            return 0
        for j, p in enumerate(row):
            if p != m[j][i] or not max(0, row[0]+m[0][j]-mass) <= p <= min(row[0], m[0][j]):
                return 0
    basis = gram_basis(m)
    return len(basis) if basis else 0


def project(m, side):
    """Gram matrix after projection onto the span of the listed signed literals."""
    a = [list(row) for row in m]
    for lit in side:
        i = abs(lit)
        col = [row[i] if lit > 0 else row[0]-row[i] for row in a]
        norm = col[i] if lit > 0 else col[0]-col[i]
        if not norm:
            continue
        for j, v in enumerate(col):
            if v:
                ratio = v/norm
                a[j] = [x-ratio*w for x, w in zip(a[j], col)]
    return [[x-y for x, y in zip(r, s)] for r, s in zip(m, a)]


def split(m):
    """Find deterministic literal spans that together cover the full space."""
    mass = m[0][0]
    for i in sorted(range(1, len(m)), key=lambda j: abs(2*m[0][j]-mass)):
        p = m[0][i]
        if not 0 < p < mass:
            continue
        sides = [[], []]
        for j in range(1, len(m)):
            q, r = m[0][j], m[i][j]
            if not 0 < q < mass:
                continue
            for lit, prob, joint in ((j, q, r), (-j, mass-q, p-r)):
                if joint in (0, prob):
                    sides[int(joint == prob)].append(lit)
        def cross(x, y):
            a, b = abs(x), abs(y)
            v = m[a][b]
            if x < 0:
                v = m[0][b]-v
            if y < 0:
                v = (m[0][a] if x > 0 else mass-m[0][a])-v
            return v
        if any(cross(x, y) for x in sides[0] for y in sides[1]):
            return "inconsistent"
        # If every row is determined directly, no Gram projection is needed.
        forced = {lit: b for b in (0, 1) for lit in sides[b]}
        right = [m[i]]
        for j in range(1, len(m)):
            if m[0][j] in (0, mass):
                right.append(m[i] if m[0][j] else [F(0)]*len(m))
            elif j in forced:
                right.append(m[j] if forced[j] else [F(0)]*len(m))
            elif -j in forced:
                right.append([v-u+w for v,u,w in zip(m[i], m[0], m[j])]
                             if forced[-j] else m[i])
            else:
                break
        else:
            left = [[x-y for x, y in zip(r, s)] for r, s in zip(m, right)]
            return left, right

        # A nonconstant centered column orthogonal to every determined
        # literal certifies that their span cannot yet cover the matrix.
        cols = {abs(j) for j in forced}
        if any(0 < m[0][j] < mass and all(m[j][k]*mass == m[0][j]*m[0][k] for k in cols)
               for j in range(1, len(m))):
            continue
        left, right = (project(m, side) for side in sides)
        if all(x+y == z for a, b, c in zip(left, right, m)
               for x, y, z in zip(a, b, c)):
            return left, right
    return None


def reconstruct(matrix, groups=()):
    """Certify a joint law, prove this table impossible, or return unknown."""
    m = [[F(x) for x in row] for row in matrix]
    groups = [tuple(row) for row in groups]
    if not m or any(len(row) != len(m) for row in m) or m[0][0] != 1:
        raise ValueError("expected square matrix of unit mass")
    if any(not 0 <= i < len(m)-1 for row in groups for i in row):
        raise ValueError("variable outside table")
    # A small rational global law exists whenever any law does (see proof).
    dim = len(m)*(len(m)+1)//2
    max_bits = lcm(*(x.denominator for row in m for x in row)).bit_length() + dim*dim.bit_length()+2
    todo, atoms, stalled = [m], [], False
    while todo:
        node = todo.pop()
        if any(v.denominator.bit_length() > max_bits for row in node for v in row):
            return "inconsistent", []
        rank = check(node)
        if not rank or any(sum(node[i+1][j] for i in row) != node[0][j]
                           for row in groups for j in range(len(m))):
            return "inconsistent", []
        if rank == 1:
            atoms.append((node[0][0], tuple(int(v > 0) for v in node[0][1:])))
            continue
        children = split(node)
        if children == "inconsistent":
            return "inconsistent", []
        if children is None:
            stalled = True
        else:
            todo.extend(children)
    if stalled:
        return "unknown", []
    if any(sum(w for w, x in atoms if (not i or x[i-1]) and (not j or x[j-1])) != v
           for i, row in enumerate(m) for j, v in enumerate(row)):
        raise ArithmeticError("replay failed")
    return "realized", atoms


def solve_grid(grid, *, max_live=340, seconds=30):
    """Try one shared table after singles. Never infer unsat from a bad table."""
    from . import bands, sudoku
    n, b = bands.shape(grid)
    if not bands.masks(grid, n, b):
        return "unsat", (), "clues"
    # Limit dense bitsets before constructing the reference exact-cover graph.
    if n > 25:
        return "unknown", (), "side cap"
    live = sudoku.singles(*sudoku.start(grid))
    if not live:
        return "unsat", (), "singles"
    fixed = sudoku.read(n, live)
    if fixed:
        return "sat", fixed, "singles"
    if live.bit_count() > max_live:
        return "unknown", (), "candidate cap"
    units = sudoku.structure(n)[0]
    bits = tuple(sudoku.bitlist(live))
    index = {x: i for i, x in enumerate(bits)}
    groups = sorted({tuple(index[x] for x in sudoku.bitlist(row & live)) for row in units})
    status, data = pair_lp(len(bits), groups, seconds=seconds)
    if status == "infeasible":
        return "unsat", (), "linear certificate"
    if status != "table":
        return "unknown", (), "unverified LP"
    verdict, atoms = reconstruct(data, groups)
    if verdict != "realized":
        return "unknown", (), "table "+verdict
    state = sum(x for x, used in zip(bits, atoms[0][1]) if used)
    answer = sudoku.read(n, state)
    if (not answer or not bands.masks(answer, n, b)
            or any(x and x != y for x, y in zip(grid, answer))):
        raise ArithmeticError("grid lift failed")
    return "sat", answer, "shared table"
