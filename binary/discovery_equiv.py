"""Exact scoring for deterministic, three-action, binary-output Moore machines.

All machines start at state zero. A word's output is the bit of the state
reached after the last action. The empty word reads the starting bit.
"""
from collections import deque
from operator import index


def _tables(machine):
    """Reject incomplete machines and negative indices before graph traversal."""
    try:
        output = tuple(map(index, machine['out']))
        edges = tuple(tuple(map(index, row)) for row in machine['next'])
    except (KeyError, TypeError) as exc:
        raise ValueError('Expected integer output and transition tables') from exc
    n = len(output)
    if not n or len(edges) != n or any(bit not in (0, 1) for bit in output):
        raise ValueError('Expected one binary output per state and a start state')
    if any(len(row) != 3 or any(v < 0 or v >= n for v in row) for row in edges):
        raise ValueError('Expected three valid successor states per row')
    return edges, output


def difference(a, b):
    """Return a shortest distinguishing word, or None for identical behavior.

    Every word reaches a pair of states. A repeated pair has the same possible
    continuations, so exhausting this finite graph checks all finite words.
    """
    left, x = _tables(a)
    right, y = _tables(b)
    queue = deque([(0, 0)])
    parent = {(0, 0): None}
    while queue:
        pair = u, v = queue.popleft()
        if x[u] != y[v]:
            actions = []
            while parent[pair] is not None:
                pair, action = parent[pair]
                actions.append(action)
            return tuple(reversed(actions))
        for action, child in enumerate(zip(left[u], right[v])):
            if child not in parent:
                parent[child] = pair, action
                queue.append(child)
    return None


def size(a):
    """Count reachable behavioral classes by refining the initial output split."""
    edges, output = _tables(a)
    reachable = {0}
    pending = [0]
    while pending:
        for child in edges[pending.pop()]:
            if child not in reachable:
                reachable.add(child)
                pending.append(child)

    groups = {u: output[u] for u in reachable}
    count = len(set(groups.values()))
    while True:
        names, refined = {}, {}
        for u in reachable:
            key = groups[u], tuple(groups[v] for v in edges[u])
            refined[u] = names.setdefault(key, len(names))
        # Each new class is a subset of an old class. Equal counts imply
        # stability, even if the numeric identifiers changed.
        if len(names) == count:
            return count
        groups, count = refined, len(names)


def combine(a, b):
    """Build the reachable product whose output is the XOR of the two bits."""
    left, x = _tables(a)
    right, y = _tables(b)
    names = {(0, 0): 0}
    queue = deque([(0, 0)])
    edges, output = [], []
    while queue:
        u, v = queue.popleft()
        output.append(x[u] ^ y[v])
        row = []
        for child in zip(left[u], right[v]):
            if child not in names:
                names[child] = len(names)
                queue.append(child)
            row.append(names[child])
        edges.append(row)
    return {'next': edges, 'out': output}
