"""Fresh transfer tasks. Only the simulator and the scorer see these tables."""
from numbers import Integral

import numpy as np

from discovery_box import FAMILIES, box


SEEDS = (61, 62, 63, 64, 65)
_NAMES = ('a switch', 'a counter', 'an armed switch', 'a delay line')
_OPERATIONS = ('both are on', 'at least one is on', 'exactly one is on',
               'only the first is on', 'only the second is on')


def _motif_edges(pattern):
    """State k records the longest matching prefix of the four-action motif."""
    edges = []
    for i in range(len(pattern)+1):
        row = []
        for action in range(3):
            tail = pattern[:i]+(action,)
            row.append(max(k for k in range(min(len(pattern), len(tail))+1)
                           if tail[len(tail)-k:] == pattern[:k]))
        edges.append(row)
    return edges


def _joint(left, right, operation, pattern):
    """Number reachable triples in breadth-first action order, starting at zero."""
    suffix = _motif_edges(pattern)
    states = [(0, 0, 0)]
    ids = {states[0]: 0}
    edges, outputs = [], []
    for i, j, k in states:
        a, b = left['out'][i], right['out'][j]
        response = (a & b, a | b, a ^ b, a & (1-b), (1-a) & b)[operation]
        outputs.append(response ^ int(bool(pattern) and k == len(pattern)))
        row = []
        for step in range(3):
            child = left['next'][i][step], right['next'][j][step], suffix[k][step]
            if child not in ids:
                ids[child] = len(states)
                states.append(child)
            row.append(ids[child])
        edges.append(row)
    return dict(next=edges, out=outputs)


def _random_table(seed, index):
    """Condition only on a nonconstant reachable response and a zero reset bit."""
    rng = np.random.default_rng([88603, seed, index])
    n = int(rng.integers(5, 11))
    while True:
        edges = rng.integers(n, size=(n, 3)).tolist()
        out = [0]+rng.integers(2, size=n-1).tolist()
        reached = [0]
        for state in reached:
            if out[state]:
                return dict(next=edges, out=out,
                            description=f'A random transition table has {n} states.')
            for child in edges[state]:
                if child not in reached:
                    reached.append(child)


def target(family, seed, index):
    """Return one resettable three-action machine, without checking the memory bank.

    The pair and near tasks use identical components for the same seed and
    index. The exception in near is active exactly while the final four
    actions match a separate uniform draw. It does not alter either component.
    """
    if family not in ('pair', 'near', 'unrelated', 'repeat'):
        raise ValueError('Unknown transfer task')
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0
           for x in (seed, index)):
        raise ValueError('Expected nonnegative integer seed and index')
    seed, index = int(seed), int(index)
    if family == 'unrelated':
        return _random_table(seed, index)
    rng = np.random.default_rng([88601, seed, index])
    i, j = rng.choice(len(FAMILIES), size=2, replace=False).tolist()
    left = box(FAMILIES[i], seed, 2*index)
    if family == 'repeat':
        return left
    right = box(FAMILIES[j], seed, 2*index+1)
    operation = int(rng.integers(len(_OPERATIONS)))
    text = (f'The first process is {_NAMES[i]} and the second is {_NAMES[j]}. '
            f'The answer is one when {_OPERATIONS[operation]}.')
    pattern = ()
    if family == 'near':
        motif = np.random.default_rng([88602, seed, index])
        pattern = tuple(motif.integers(3, size=4).tolist())
        letters = ''.join('ABC'[a] for a in pattern)
        text += f' Invert that answer when the sequence ends in {letters}.'
    return dict(_joint(left, right, operation, pattern), description=text)
