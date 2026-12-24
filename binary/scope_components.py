"""117. Group unresolved binary choices and score candidate measurements."""

from collections import defaultdict
from operator import index

import numpy as np


def partition(rows, sites):
    """Return the free components of observed unary and pair equations.

    Each pair edge carries the observed XOR of its endpoints. Connecting
    a unary equation to a constant zero vertex fixes the entire component.
    Check the signs even though only membership matters for a future flip.
    """
    graph = {index(i): [] for i in sites}
    if any(i < 0 for i in graph):
        raise ValueError('Expected nonnegative binary site indices')
    graph[-1] = []
    for mask, rhs in rows:
        mask, rhs = index(mask), index(rhs)
        if mask < 0 or mask.bit_count() > 2 or rhs not in (0, 1):
            raise ValueError('Expected a binary equation on at most two sites')
        if not mask:
            if rhs:
                raise ValueError('Inconsistent constant equation')
            continue
        a = mask.bit_length()-1
        b = (mask ^ (1 << a)).bit_length()-1
        if a not in graph or b not in graph:
            raise ValueError('Equation refers to a site outside the binary support')
        graph[a].append((b, rhs))
        graph[b].append((a, rhs))

    values, groups = {}, []
    for root in sorted(graph):  # the constant vertex comes first
        if root in values:
            continue
        values[root] = 0
        members = [root]
        for i in members:
            for j, sign in graph[i]:
                v = values[i] ^ sign
                if j not in values:
                    values[j] = v
                    members.append(j)
                elif values[j] != v:
                    raise ValueError('Inconsistent signed component')
        if root != -1:
            groups.append(tuple(sorted(members)))
    return tuple(groups)


def readout(groups, options, origins):
    """Predict (rank gain, newly fixed sites) from arrivals before the probe.

    Members of a group all flip together, including those with opposite
    label values. For an initially empty destination with at most two
    potential senders, preserving its outcome requires an even number of
    flips. One sender fixes a group. Two senders equate their group flips,
    with no constraint if the groups already coincide. Skip larger fan-in.
    """
    options = np.asarray(options)
    if options.ndim != 2 or options.shape[1] != 2 or options.dtype.kind not in 'iu':
        raise ValueError('Expected two destination indices per site')
    owner = {i: g for g, members in enumerate(groups, 1) for i in members}
    sources = list(map(index, origins))
    occupied = set(sources)
    if (len(occupied) != len(sources)
            or any(i < 0 or i >= len(options) or i not in owner for i in sources)):
        raise ValueError('Expected distinct origins in free groups')
    incoming = defaultdict(list)
    for i, (a, b) in zip(sources, options[sources].tolist(), strict=True):
        if not (0 <= a < len(options) and 0 <= b < len(options)):
            raise ValueError('Invalid destination')
        if a == b:
            incoming[a].append(0)  # one fixed proposal has zero variation
        else:
            incoming[a].append(owner[i])
            incoming[b].append(owner[i])

    # Group zero represents a fixed flip of zero. Each successful union
    # eliminates exactly one independent bit. Weight roots by site count.
    weight = [0] + [len(group) for group in groups]
    parent = list(range(len(weight)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    gain = 0
    for destination, senders in incoming.items():
        if destination in occupied or len(senders) > 2:
            continue
        a = find(senders[0])
        b = find(senders[1] if len(senders) == 2 else 0)
        if a != b:
            if weight[a] < weight[b]:
                a, b = b, a
            parent[b] = a
            weight[a] += weight[b]
            gain += 1
    return gain, weight[find(0)]
