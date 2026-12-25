"""Necessary conditions for the last few moves in a 24×24 binary world.

A minus arrow followed by a plus arrow is a cut. Neither occupied site
can move across that edge, even if a move is blocked. The chains between
cuts have signs +...+−...−, so each chain updates independently in one
command. Invert its full local truth table and carry only predecessor
bits common to every match. A real path must obey all those bits. Dropping
correlations can admit extra endings but cannot rule out a real one.

Long chains and rings without a cut give no constraints. With a chain
limit of 14, each column of a truth table needs at most 16,384 bits.
"""
from functools import lru_cache
from operator import itemgetter

import numpy as np


N = 24
LIMIT = 14
UNKNOWN = 2


def _chains(links, command):
    """Each yielded chain begins just after a cut, including wraparound."""
    field = links[..., command]
    ids = np.arange(N*N).reshape(N, N)
    if command:
        field, ids = field.T, ids.T
    for signs, indices in zip(field.tolist(), ids.tolist(), strict=True):
        for start in range(N):
            if signs[start-1] or not signs[start]:
                continue
            split = 1
            while signs[(start+split) % N]:
                split += 1
            size = split+1
            while not signs[(start+size) % N]:
                size += 1
            if size <= LIMIT:
                sites = tuple(indices[(start+i) % N] for i in range(size))
                yield sites, split, itemgetter(*sites)


@lru_cache(maxsize=LIMIT*LIMIT)
def _table(size, split):
    """Bit j in each column represents local input configuration j."""
    states = 1 << size
    full = (1 << states)-1
    before = []
    for i in range(size):
        # At site i, runs of 2**i zeros and ones alternate.
        run = 1 << i
        column = ((1 << run)-1) << run
        length = 2*run
        while length < states:
            column |= column << length
            length *= 2
        before.append(column)
    left = [before[i-1] if 0 < i <= split else 0 for i in range(size)]
    right = [before[i+1] if split <= i+1 < size else 0 for i in range(size)]
    blocked = [before[i] | (left[i] & right[i]) for i in range(size)]
    after = []
    for i, occupied in enumerate(before):
        target = i+1 if i < split else i-1
        stays = occupied & blocked[target]
        enters = ~occupied & (left[i] ^ right[i])
        after.append(stays | enters)
    return full, tuple(before), tuple(after)


@lru_cache(maxsize=4096)
def _inverse(split, output):
    """Return forced input bits, or None when no predecessor can match."""
    if output.count(UNKNOWN) == len(output):
        return output
    matches, before, after = _table(len(output), split)
    for observed, column in zip(output, after, strict=True):
        if observed != UNKNOWN:
            matches &= column if observed else ~column
            if not matches:
                return None
    return tuple(0 if not (column & matches) else
                 1 if not (~column & matches) else UNKNOWN for column in before)


def endings(links, goal, depth):
    """Return possible final command tuples in lexicographic execution order.

    A missing suffix is impossible under this map. A returned suffix
    may still be impossible or unreachable from a given start. No search
    history, generating commands, simulator or initial board are needed.
    """
    if (isinstance(depth, bool) or not isinstance(depth, (int, np.integer))
            or not 0 <= depth <= 8):
        raise ValueError('Expected a suffix depth from 0 to 8')
    links, goal = np.asarray(links), np.asarray(goal)
    if (links.shape != (N, N, 2) or goal.shape != (N, N)
            or any(a.dtype.kind not in 'bui' or ((a != 0) & (a != 1)).any()
                   for a in (links, goal))):
        raise ValueError('Expected a binary 24×24×2 map and 24×24 goal')
    axes = [tuple(_chains(links, b)) for b in (0, 1)]

    @lru_cache(maxsize=512)
    def predecessor(state, command):
        result = [UNKNOWN]*(N*N)
        for sites, split, extract in axes[command]:
            bits = _inverse(split, extract(state))
            if bits is None:
                return None
            for position, value in zip(sites, bits, strict=True):
                result[position] = value
        return bytes(result)

    front = [((), goal.astype('u1').tobytes())]
    for _ in range(int(depth)):
        # Prepending commands in this order keeps the list sorted.
        front = [((b,)+word, prior) for b in (0, 1) for word, state in front
                 if (prior := predecessor(state, b)) is not None]
    predecessor.cache_clear()
    return tuple(word for word, _ in front)
