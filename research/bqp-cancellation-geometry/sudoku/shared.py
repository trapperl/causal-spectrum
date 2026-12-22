"""Exact-cover graph for Sudoku, with optional integer deductions before sharing."""
from dataclasses import dataclass
from math import isqrt

from .arithmetic import Inconsistent, binary_moves, from_groups, propagate
from .nonlinear import Answer

ZERO = Answer(0, 0, 0)
ONE = Answer(1, 0, 0)


@dataclass(frozen=True)
class Report:
    answer: Answer | None
    states: int
    arcs: int
    hits: int
    dead: int
    peak: int


def _instance(grid, project):
    n = isqrt(len(grid))
    b = isqrt(n)
    if not n or n*n != len(grid) or b*b != n or any(
            type(d) is not int or not 0 <= d <= n for d in grid):
        raise ValueError('expected a flat square-box Sudoku with zero for blanks')

    def groups(i, d):
        r, c = divmod(i, n)
        box = (r//b)*b + c//b
        return (i, n*n+r*n+d, 2*n*n+c*n+d, 3*n*n+box*n+d)

    needed = set(range(4*n*n))
    fixed = bytearray((n**3+7)//8)
    for i, d in enumerate(grid):
        if d:
            cover = groups(i, d-1)
            if not needed.issuperset(cover):
                raise Inconsistent('conflicting clues')
            needed.difference_update(cover)
            j = i*n+d-1
            fixed[j//8] |= 1 << (j%8)
    options = {g: [] for g in sorted(needed)}
    covers = {}
    for i, given in enumerate(grid):
        if given:
            continue
        for d in range(n):
            cover = groups(i, d)
            if needed.issuperset(cover):
                x = i*n+d+1
                covers[x] = frozenset(cover)
                for g in cover:
                    options[g].append(x)
    if project and needed:
        equations = list(options.values())
        moves = binary_moves(from_groups(equations))
        propagate(equations, moves)
        for x, value in moves.items():
            if value:
                fixed[(x-1)//8] |= 1 << ((x-1)%8)
                needed.difference_update(covers[x])
        options = {g: [x for x in options[g] if x not in moves] for g in needed}
    return frozenset(needed), options, covers, int.from_bytes(fixed, "little")


def solve(grid, *, project=True, limit=100000):
    """Return exact count and supports, or answer=None at the distinct-state cap."""
    if type(limit) is not int or limit < 1:
        raise ValueError('positive integer state limit required')
    try:
        root, options, covers, fixed = _instance(grid, project)
    except Inconsistent:
        return Report(ZERO, 0, 0, 0, 0, 0)
    layers = []
    current = {root: []}
    states = peak = 1
    arcs = hits = dead = 0
    while current:
        layers.append(current)
        following = {}
        for remaining, edges in current.items():
            if not remaining:
                continue
            best = None
            for g in sorted(remaining):
                candidates = [x for x in options[g] if covers[x] <= remaining]
                if best is None or len(candidates) < len(best):
                    best = candidates
                if not best:
                    break
            for x in best:
                child = remaining - covers[x]
                if child in following:
                    hits += 1
                else:
                    if states == limit:
                        return Report(None, states, arcs, hits, dead, peak)
                    following[child] = []
                    states += 1
                    peak = max(peak, len(following))
                edges.append((x, child))
                arcs += 1
            if not edges:
                dead += 1
        current = following

    below = {}
    for layer in reversed(layers):
        values = {}
        for remaining, edges in layer.items():
            if not remaining:
                values[remaining] = ONE
                continue
            total = possible = forced = 0
            for x, child in edges:
                tail = below[child]
                if tail.count:
                    bit = 1 << (x-1)
                    possible |= bit | tail.possible
                    must = bit | tail.forced
                    forced = must if not total else forced & must
                    total += tail.count
            values[remaining] = Answer(total, possible, forced)
        below = values
    answer = below[root]
    if answer.count:
        answer = Answer(answer.count, answer.possible | fixed, answer.forced | fixed)
    return Report(answer, states, arcs, hits, dead, peak)
