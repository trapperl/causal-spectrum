"""Minimum coordinate set hitting every cubic monomial, with certified bounds.

Fixing the returned coordinates to constants makes every remaining term
quadratic on a cubic input. This measures coordinate subspaces only.
"""
from dataclasses import dataclass


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


@dataclass(frozen=True)
class CoverResult:
    mask: int
    lower_bound: int
    nodes: int

    @property
    def optimal(self):
        return self.lower_bound == self.mask.bit_count()


def bounded_coordinate_cover(phase, n, node_cap=20000):
    if n < 0 or node_cap < 0:
        raise ValueError("negative dimension or node cap")
    all_variables = (1 << n) - 1
    edges = set()
    for term in phase:
        if term < 0 or term & ~all_variables or term.bit_count() > 3:
            raise ValueError("expected cubic phase on the specified coordinates")
        if term.bit_count() == 3:
            edges.add(term)
    if not edges:
        return CoverResult(0, 0, 0)

    edges = sorted(edges)
    incident = {}
    for i, edge in enumerate(edges):
        for vertex in bits(edge):
            incident[vertex] = incident.get(vertex, 0) | (1 << i)
    full = (1 << len(edges)) - 1

    # Greedy cover is always feasible, including when the search exhausts its budget.
    uncovered = full
    best = 0
    while uncovered:
        vertex = max(incident, key=lambda v: ((incident[v] & uncovered).bit_count(), -v))
        best |= vertex
        uncovered &= ~incident[vertex]

    def inspect(remaining):
        degrees = {v: (rows & remaining).bit_count() for v, rows in incident.items()}
        max_degree = max(degrees.values())
        lower = (remaining.bit_count() + max_degree - 1) // max_degree
        residual = [edges[bit.bit_length()-1] for bit in bits(remaining)]
        residual.sort(key=lambda edge: sum(degrees[v] for v in bits(edge)))
        occupied = 0
        packing = 0
        for edge in residual:
            if not occupied & edge:
                occupied |= edge
                packing += 1
        # Branch on a hard-to-cover edge, trying high-coverage vertices first.
        choices = sorted(bits(residual[0]), key=lambda v: (-degrees[v], v))
        return max(lower, packing), choices

    nodes = 0
    failed = {}  # Largest allowance already proved infeasible for a residual.
    class BudgetReached(Exception):
        pass

    def decision(remaining, allowance):
        nonlocal nodes
        if not remaining:
            return 0
        if allowance <= 0 or allowance <= failed.get(remaining, -1):
            return None
        if nodes >= node_cap:
            raise BudgetReached
        nodes += 1
        lower, choices = inspect(remaining)
        if lower <= allowance:
            for vertex in choices:
                tail = decision(remaining & ~incident[vertex], allowance - 1)
                if tail is not None:
                    return tail | vertex
        failed[remaining] = allowance
        return None

    lower, _ = inspect(full)
    while lower < best.bit_count():
        try:
            answer = decision(full, lower)
        except BudgetReached:
            break
        if answer is not None:
            assert answer.bit_count() == lower
            best = answer
            break
        lower += 1
    assert all(best & edge for edge in edges)
    return CoverResult(best, lower, nodes)


def coordinate_cover(phase, n, node_cap=20000):
    """Return a feasible mask, proof-of-optimality flag, and visited search nodes."""
    result = bounded_coordinate_cover(phase, n, node_cap)
    return result.mask, result.optimal, result.nodes


def self_test():
    from itertools import combinations
    from random import Random
    rng = Random(2801)
    checked = 0
    for n in range(1, 10):
        terms = [sum(1 << i for i in indices) for indices in combinations(range(n), 3)]
        for _ in range(20):
            phase = [term for term in terms if rng.randrange(5) == 0]
            want = min(m.bit_count() for m in range(1 << n) if all(m & t for t in phase))
            for budget in (0, 3, 20000):
                answer = bounded_coordinate_cover(phase, n, budget)
                assert all(answer.mask & t for t in phase)
                assert answer.lower_bound <= want <= answer.mask.bit_count()
                if budget == 20000:
                    assert answer.optimal and answer.lower_bound == want
                checked += 1
    print(f"PASS {checked} bounded and exhaustive comparisons")


if __name__ == "__main__":
    self_test()
