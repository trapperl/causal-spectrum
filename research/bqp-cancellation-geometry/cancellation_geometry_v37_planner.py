"""Exact incremental min-fill ordering for binary-mask factors."""
from collections import Counter
from heapq import heapify, heappop, heappush
from bqp_experiment_v5 import BudgetExceeded, bitlist


def adjacency(poly, variables):
    graph = {x: 0 for x in bitlist(variables)}
    for term in poly:
        if term & (term - 1):
            for x in bitlist(term):
                graph[x] |= term ^ x
    return graph


def fill_score(graph, neighbors):
    # Each missing edge is counted from both ends.
    degree = neighbors.bit_count()
    if degree < 2:
        return 0
    edges_twice = sum((graph[a] & neighbors).bit_count() for a in bitlist(neighbors))
    return (degree * (degree - 1) - edges_twice) // 2


def bitset_rescan(poly, variables, max_width=24):
    """Representation control: recompute every surviving vertex's exact score."""
    graph = adjacency(poly, variables)
    order = []
    width = 0
    while graph:
        _, degree, x = min((fill_score(graph, ns), ns.bit_count(), x)
                           for x, ns in graph.items())
        width = max(width, degree + 1)
        if width > max_width:
            raise BudgetExceeded(f'modular factor width {width}')
        order.append(x)
        neighbors = graph.pop(x)
        for a in bitlist(neighbors):
            graph[a] = (graph[a] | neighbors) ^ (x | a)
    return order, width


def elimination_order(poly, variables, max_width=24, *, stats=None):
    """Match the original (min fill, degree, bit ID) key and width exceptions."""
    graph = adjacency(poly, variables)
    scores = {x: fill_score(graph, ns) for x, ns in graph.items()}
    queue = [(scores[x], ns.bit_count(), x) for x, ns in graph.items()]
    heapify(queue)
    if stats is not None:
        stats['full_scores'] += len(graph)
    order = []
    width = 0
    while graph:
        while True:
            cost, degree, x = heappop(queue)
            if x in graph and scores[x] == cost and graph[x].bit_count() == degree:
                break
        width = max(width, degree + 1)
        if width > max_width:
            raise BudgetExceeded(f'modular factor width {width}')
        order.append(x)
        neighbors = graph.pop(x)
        del scores[x]
        outside_mask = ~(neighbors | x)
        if cost:
            # Endpoints inside the new clique get rescored after the merge.
            # An outside vertex keeps its neighbors, but each added edge
            # joining two of them removes one missing pair from its score.
            losses = Counter()
            remaining = neighbors
            for a in bitlist(neighbors):
                remaining ^= a
                for b in bitlist(remaining & ~graph[a]):
                    losses.update(bitlist(graph[a] & graph[b] & outside_mask))
            for v, loss in losses.items():
                scores[v] -= loss
                heappush(queue, (scores[v], graph[v].bit_count(), v))
            if stats is not None:
                stats['outside_updates'] += len(losses)
        for a in bitlist(neighbors):
            graph[a] = (graph[a] | neighbors) ^ (x | a)
        for a in bitlist(neighbors):
            if cost:
                scores[a] = fill_score(graph, graph[a])
            else:
                # No added edges. Removing x removes its missing pairs with
                # a's neighbors outside the clique and changes nothing else.
                scores[a] -= (graph[a] & outside_mask).bit_count()
            heappush(queue, (scores[a], graph[a].bit_count(), a))
        if stats is not None:
            stats['full_scores' if cost else 'clique_deltas'] += degree
    return order, width
