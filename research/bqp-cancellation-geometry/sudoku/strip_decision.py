"""Decision and witness for exact-one systems with groups of size at most three."""
from collections import Counter, defaultdict
from itertools import combinations, product

from .borrow import terminal


def strip_groups(rows, cols, holes):
    """Yield all nontrivial Sudoku requirements from missing sets in a Latin strip."""
    needs = {(k, i, c): [] for k, palettes in enumerate((rows, cols))
             for i, palette in enumerate(palettes) for c in palette}
    for i, j in sorted(holes):
        cell = []
        for c in sorted(set(rows[i]) & set(cols[j])):
            option = i, j, c
            cell.append(option)
            needs[0, i, c].append(option)
            needs[1, j, c].append(option)
        yield cell
    yield from needs.values()


def contract(groups):
    """Each two-choice group complements its ends. Return signed component IDs."""
    neighbors = defaultdict(list)
    for row in groups:
        if len(row) > 3:
            raise ValueError("group too large")
        if not row:
            return None
        if len(row) == 2:
            x, y = row
            neighbors[x].append(y)
            neighbors[y].append(x)
    labels = {}
    size = 0
    for row in groups:
        for x in row:
            if x in labels:
                continue
            size += 1
            labels[x] = size
            todo = [x]
            for u in todo:
                for v in neighbors[u]:
                    if v not in labels:
                        labels[v] = -labels[u]
                        todo.append(v)
                    elif labels[v] != -labels[u]:
                        return None
    rules = {tuple(sorted(labels[x] for x in row)) for row in groups if len(row) != 2}
    return labels, sorted(rules)


def prepare(rules):
    """Project one private occurrence per eligible triple, then pack disjoint triples."""
    counts = Counter(abs(x) for row in rules for x in row)
    deferred, hard, packing = [], [], []
    marked = set()
    for row in rules:
        if len(row) == 3:
            private = next((x for x in row if counts[abs(x)] == 1), None)
            if private is not None:
                deferred.append((private, tuple(x for x in row if x != private)))
                continue
            if not marked.intersection(map(abs, row)):
                packing.append(row)
                marked.update(map(abs, row))
        hard.append(row)
    return deferred, hard, packing


def residual(variables, deferred, hard, fixed):
    """Solve the remaining unary and binary conditions using the existing pair pass."""
    banned = defaultdict(set)
    forced = set(fixed)

    def forbid(x, y):
        if x == y:
            forced.add(-x)
        elif x != -y:
            banned[x].add(y)
            banned[y].add(x)

    for _, pair in deferred:
        forbid(*pair)
    for row in hard:
        for x, y in combinations(row, 2):
            forbid(x, y)
        if any(x in fixed for x in row):
            continue
        left = [x for x in row if -x not in fixed]
        if not left:
            return None
        if len(left) == 1:
            forced.add(left[0])
        elif len(left) == 2:
            forbid(-left[0], -left[1])
        else:
            raise ArithmeticError("packing missed a triple")
    rows = [tuple(x for x in (i, -i) if -x not in forced) for i in sorted(variables)]
    chosen = terminal(rows, banned)
    if chosen is None:
        return None
    result = set(chosen)
    for x, pair in deferred:
        result.add(-x if result.intersection(pair) else x)
    return result


def solve(groups, *, max_packing=0):
    """Return status, chosen option set, statistics. None lifts the packing cap."""
    groups = [tuple(row) for row in groups]
    data = contract(groups)
    if data is None:
        return "unsat", set(), {"reason": "empty group or odd cycle"}
    labels, rules = data
    deferred, hard, packing = prepare(rules)
    variables = set(map(abs, labels.values())) - {abs(x) for x, _ in deferred}
    info = dict(bits=len(variables) + len(deferred), rules=len(rules),
                private=len(deferred), packing=len(packing), attempts=0)
    if max_packing is not None and len(packing) > max_packing:
        return "unknown", set(), info
    for branch in product(range(3), repeat=len(packing)):
        info["attempts"] += 1
        fixed = {x if j == i else -x for row, i in zip(packing, branch)
                 for j, x in enumerate(row)}
        if any(-x in fixed for x in fixed):
            continue
        result = residual(variables, deferred, hard, fixed)
        if result is not None:
            chosen = {x for x, lit in labels.items() if lit in result}
            if not all(sum(x in chosen for x in row) == 1 for row in groups):
                raise ArithmeticError("incorrect reconstruction")
            return "sat", chosen, info
    return "unsat", set(), info


def solve_grid(grid, *, max_packing=0):
    """Direct ordinary Sudoku entry point. Return one solution or unsat/unknown."""
    from . import bands
    from .sudoku import bitlist

    n, q = bands.shape(grid)
    used = bands.masks(grid, n, q)
    if used is None:
        return "unsat", (), {"reason": "clue conflict"}
    full = (1 << n) - 1
    groups = {(axis, i, bit): [] for axis, masks in enumerate(used)
              for i, mask in enumerate(masks) for bit in bitlist(full ^ mask)}
    cells = []
    for pos, value in enumerate(grid):
        if value:
            continue
        i, j = divmod(pos, n)
        k = (i//q)*q + j//q
        choices = full & ~(used[0][i] | used[1][j] | used[2][k])
        if choices.bit_count() > 3:
            return "unknown", (), {"reason": "wide cell"}
        cells.append([])
        for bit in bitlist(choices):
            option = pos, bit.bit_length()
            cells[-1].append(option)
            for axis, unit in enumerate((i, j, k)):
                groups[axis, unit, bit].append(option)
    if any(len(row) > 3 for row in groups.values()):
        return "unknown", (), {"reason": "wide unit"}
    status, chosen, info = solve(cells + list(groups.values()), max_packing=max_packing)
    if status != "sat":
        return status, (), info
    result = list(grid)
    for pos, value in chosen:
        result[pos] = value
    if 0 in result or not bands.masks(result, n, q):
        raise ArithmeticError("invalid board")
    return status, tuple(result), info
