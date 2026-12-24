"""117. Select independent measurements when occupying a site changes the rows.

An unresolved origin is an edge between its two candidate destinations.
Observing arrivals deletes occupied rows of the incidence matrix. Rank is
lost on cycles or paths with both endpoints occupied. Enumerate those local
obstructions, then solve independent blocks of the selection problem.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

import scope_components as components


def _minimal(sets):
    """Discard supersets of an already forbidden set. Use a canonical order."""
    retained = []
    index = defaultdict(list)
    for c in sorted(set(sets), key=lambda t: (len(t), sorted(t))):
        if not c:
            raise ValueError('Empty conflict')
        if any(t <= c for i in c for t in index[i]):
            continue
        retained.append(c)
        for i in c:
            index[i].append(c)
    return tuple(retained)


def conflicts(groups, options):
    """Minimal forbidden selections including at-most-one per component.

    With at most two candidate senders per target, every landing graph is
    a union of paths and cycles. Starting at each edge in both directions
    finds every possible segment, including cycles of two parallel edges.
    """
    edges = {i: tuple(map(int, options[i])) for group in groups for i in group}
    incident = defaultdict(list)
    for i, (a, b) in edges.items():
        if a == b:
            raise ValueError('Expected distinct landing choices')
        incident[a].append(i)
        incident[b].append(i)
    if any(len(adj) > 2 for adj in incident.values()):
        raise ValueError('Nonbinary arrival geometry')
    bad = {frozenset(pair) for group in groups for pair in combinations(group, 2)}
    for i, (a, b) in edges.items():
        for start, end in ((a, b), (b, a)):
            edge, path = i, {i}
            while True:
                if end == start:
                    bad.add(frozenset(path))
                    break
                if start in edges and end in edges:
                    bad.add(frozenset(path | {start, end}))
                if len(incident[end]) == 1:
                    break
                j, k = incident[end]
                edge = j if k == edge else k
                path.add(edge)
                u, v = edges[edge]
                end = u if v == end else v
    return _minimal(bad)


def _blocks(sets):
    """Separate constraints sharing no selectable origin."""
    index = defaultdict(list)
    for j, c in enumerate(sets):
        for i in c:
            index[i].append(j)
    seen = set()
    for j in range(len(sets)):
        if j in seen:
            continue
        queue = [j]
        seen.add(j)
        for k in queue:
            for i in sets[k]:
                for other in index[i]:
                    if other not in seen:
                        seen.add(other)
                        queue.append(other)
        yield tuple(sets[k] for k in sorted(queue))


def cover(sets, costs, limit=20000):
    """Delete a minimum-cost hitting set. A capped block stays feasible.

    Costs are positive integers encoding the lexicographic preference.
    Reuse equal residual problems and split them whenever possible.
    """
    memo = {}
    capped = False

    def solve(todo):
        nonlocal capped
        if not todo:
            return 0, frozenset()
        if todo in memo:
            return memo[todo]
        if len(memo) >= limit:
            capped = True
            deleted = set()
            while todo:
                freq = Counter(i for c in todo for i in c)
                v = max(freq, key=lambda i: (freq[i], -costs[i], -i))
                deleted.add(v)
                todo = tuple(c for c in todo if v not in c)
            return sum(costs[i] for i in deleted), frozenset(deleted)
        forced = frozenset(i for c in todo if len(c) == 1 for i in c)
        if forced:
            cost, rest = solve(tuple(c for c in todo if not c & forced))
            result = cost+sum(costs[i] for i in forced), rest | forced
        else:
            blocks = list(_blocks(todo))
            if len(blocks) > 1:
                parts = [solve(part) for part in blocks]
                result = sum(c for c, _ in parts), frozenset().union(*(s for _, s in parts))
            else:
                freq = Counter(i for c in todo for i in c)
                v = max(freq, key=lambda i: (freq[i], -costs[i], -i))
                cost, rest = solve(tuple(c for c in todo if v not in c))
                omit = cost+costs[v], rest | {v}
                keep = solve(_minimal(c-{v} for c in todo))
                result = keep if keep[0] <= omit[0] else omit
        memo[todo] = result
        return result

    _, deleted = solve(sets)
    return deleted, len(memo), not capped


@dataclass(frozen=True)
class Board:
    bit: int
    origins: tuple
    gain: int
    guarantee: int


def evaluate(groups, targets, bit, origins):
    origins = tuple(sorted(map(int, origins)))
    gain, guarantee = components.readout(groups, targets[bit], origins)
    return Board(bit, origins, gain, guarantee)


def _design(groups, targets, bit, priority):
    bad = conflicts(groups, targets[bit])
    # One more recovered component outweighs all possible site gains.
    # One more recovered site outweighs all possible margin gains.
    sites = sum(map(len, groups))
    scale = 1+sum(len(c)*p for c, p in zip(groups, priority, strict=True))
    costs = {i: (sites+1+len(c))*scale+p
             for c, p in zip(groups, priority, strict=True) for i in c}
    removed, states, exact = cover(bad, costs)
    board = evaluate(groups, targets, bit, costs.keys()-removed)
    if board.gain != len(board.origins):
        raise ValueError('Forbidden-set search produced dependent measurements')
    score = sum(costs[i] for i in board.origins)
    return board, score, dict(exact=exact, states=states, conflicts=len(bad),
                              gain=board.gain, guarantee=board.guarantee)


def plan(groups, targets, weight, previous, rng):
    """Lock every design before any second response. RNG is for the control."""
    if not groups:
        return {}, {}
    priority = [round((1-float(np.min(weight[list(c)])))*1_000_000) for c in groups]
    designs = [_design(groups, targets, b, priority) for b in (0, 1)]
    # Each independent design reveals exactly a set of coordinate bits.
    # Order them by inclusion when they are comparable. When neither
    # contains the other use rank, then coverage, then uncertainty.
    owner = {i: j for j, c in enumerate(groups) for i in c}
    a, b = [{owner[i] for i in panel.origins} for panel, _, _ in designs]
    if a < b or b < a:
        winner = designs[int(a < b)][0]
    else:
        winner, _, _ = max(designs, key=lambda t: t[1])
    k, bit = winner.gain, winner.bit
    sites = sorted(i for c in groups for i in c)
    uniform = rng.choice(sites, k, replace=False)
    low = sorted(sites, key=lambda i: (weight[i], i))[:k]
    order = sorted(range(len(groups)), key=lambda j: (-len(groups[j]), -priority[j], j))
    roots = [groups[j][0] for j in order[:k]]
    plans = dict(planned=winner, repeat=evaluate(groups, targets, previous, winner.origins),
                 random=evaluate(groups, targets, bit, uniform),
                 margin=evaluate(groups, targets, bit, low),
                 roots=evaluate(groups, targets, bit, roots),
                 all=evaluate(groups, targets, bit, sites))
    return plans, dict(commands=[d for _, _, d in designs], common=len(a & b),
                       incomparable=bool(a-b and b-a))

