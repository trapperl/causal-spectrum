"""Lift the equality case of the graph square test back into a Sudoku strip."""
from collections import Counter, defaultdict
from itertools import product

from . import phases, strip_decision


def echelon(matrix):
    """Fraction-free symmetric elimination. None means the matrix is indefinite."""
    a = [list(row) for row in matrix]
    n = len(a)
    divisor = 1
    pivots = []
    for j in range(n):
        p = a[j][j]
        if p < 0 or (p == 0 and any(a[j][j+1:])):
            return None
        if p == 0:
            continue
        pivots.append(j)
        for i in range(j+1, n):
            for k in range(i, n):
                entry, rem = divmod(p*a[i][k] - a[j][i]*a[j][k], divisor)
                if rem:
                    raise ArithmeticError("inexact elimination")
                a[i][k] = a[k][i] = entry
        divisor = p
    return a, pivots


def color(graph, cap=2):
    """Exact for positive semidefinite square matrices of nullity <= cap."""
    n = len(graph)
    if not n or not any(graph):
        return "sat", (0,)*n, 0
    total = sum(map(len, graph))
    matrix = [[total if i == j else (2*n if j in graph[i] else 0)
               for j in range(n)] for i in range(n)]
    state = echelon(matrix)
    if state is None:
        return "unknown", (), None
    a, pivots = state
    free = sorted(set(range(n)) - set(pivots))
    r = len(free)
    if r > cap:
        return "unknown", (), r
    for assignment in product(range(3), repeat=r):
        labels = [None]*n
        for i, c in zip(free, assignment):
            labels[i] = c
        for i in reversed(pivots):
            # A single centered code in {-1,0,1} suffices for reconstruction.
            num = -sum(a[i][j]*(labels[j]-1) for j in range(i+1, n))
            code, rem = divmod(num, a[i][i])
            if rem or abs(code) > 1:
                break
            labels[i] = code+1
        else:
            if all(labels[i] != labels[j] for i in range(n) for j in graph[i]):
                return "sat", tuple(labels), r
    return "unsat", (), r


def recover(rules):
    """Recover independent aligned regions and names of shared slack variables."""
    if not rules or any(len(row) != 3 or len(set(map(abs, row))) != 3 for row in rules):
        return
    degree = Counter(x for row in rules for x in row)
    if any(-x in degree or d < 2 for x, d in degree.items()):
        return
    rows, conflicts = [], defaultdict(set)
    slack = defaultdict(list)
    for row in rules:
        keys = [x for x in row if degree[x] == 2]
        if not keys:
            rows.append(row)
        elif len(keys) == 1:
            a, b = (x for x in row if x != keys[0])
            conflicts[a].add(b)
            conflicts[b].add(a)
            slack[keys[0]].append((a, b))
        else:
            return
    heavy = [x for row in rows for x in row]
    if len(set(heavy)) != len(heavy) or set(heavy) != set(degree)-set(slack):
        return
    regions = list(phases.regions(rows, conflicts))
    if sum(len(ids) for ids, *_ in regions) != len(rows) or any(t[-1] for t in regions):
        return
    return regions, slack


def solve(groups, *, cap=2):
    """Accept anonymous exact-one groups. Never infer rejection from a failed lift."""
    groups = [tuple(row) for row in groups]
    data = strip_decision.contract(groups)
    if data is None:
        return "unsat", set(), []
    labels, rules = data
    found = recover(rules)
    if found is None:
        return "unknown", set(), []
    regions, slack = found
    stats, values = [], {}
    for _, menus, graph, _ in regions:
        status, colors, r = color(graph, cap)
        stats.append((len(graph), status, r))
        if status == "unsat":
            return status, set(), stats
        if status != "sat":
            return "unknown", set(), stats
        for row, c in zip(menus, colors):
            for j, lit in enumerate(row):
                values[lit] = int(j == c)
    # Synchronize the two copies by transported column signatures.
    if len(regions) == 2:
        incident = defaultdict(set)
        for key, pairs in slack.items():
            for a, b in pairs:
                incident[a].add(key)
                incident[b].add(key)
        def signatures(menus):
            return {frozenset(incident[x]): x for row in menus for x in row}
        first, second = [signatures(t[1]) for t in regions]
        if first.keys() == second.keys() and len(first)*2 == len(values):
            for key in first:
                values[second[key]] = values[first[key]]
    for key, pairs in slack.items():
        a, b = pairs[0]
        values[key] = 1-values[a]-values[b]
    if any(v not in (0, 1) for v in values.values()):
        return "unknown", set(), stats
    truth = {key if value else -key for key, value in values.items()}
    chosen = {x for x, lit in labels.items() if lit in truth}
    if not all(sum(x in chosen for x in row) == 1 for row in groups):
        return "unknown", set(), stats
    return "sat", chosen, stats
