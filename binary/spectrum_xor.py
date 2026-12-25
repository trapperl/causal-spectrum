"""Compose independent measured differences and infer missing factors by cancellation."""
from collections import Counter
from itertools import combinations

import numpy as np

import spectrum_columns as columns
import spectrum_share


def orbit(x):
    return frozenset(columns._rotations(int(x)))


def product(a, b):
    return {u ^ v for u in orbit(a) for v in orbit(b)}


def _complete(history):
    """Infer four offsets of two unknown factors from three observed offsets.

    If x=A ^ B and y=A ^ R(B) then y ^ R(x ^ y) = A ^ R²(B).
    Try both orders and all relative alignments. Require a third distinct
    observed orbit to agree. Retain direct observations in case of a tie.
    """
    proposals = set()
    for u, v in combinations(history, 2):
        for x, base in ((u, v), (v, u)):
            for y in orbit(base):
                delta = x ^ y
                z = y ^ (((delta << 6) | (delta >> 18)) & 0xffffff)
                w = z ^ (((delta << 12) | (delta >> 12)) & 0xffffff)
                family = frozenset((u, v, min(orbit(z)), min(orbit(w))))
                if len(family) == 4 and len(history & family) >= 3:
                    proposals.add(family)
    if proposals:
        score = max(len(f & history) for f in proposals)
        best = [f for f in proposals if len(f & history) == score]
        if len(best) == 1:
            return best[0]
    return history


def predict(sources, past, *, keep_ties=False):
    if len(sources) == 2:
        return product(*sources)
    # Rotations of the very same observation cannot corroborate a factor.
    history = {min(orbit(h)) for h in past}
    if sources:
        # Given one source, cancel it at every orientation. Two distinct
        # target orbits that imply the same missing source corroborate it.
        a = sources[0]
        votes = Counter()
        for t in history:
            votes.update({min(orbit(t ^ r)) for r in orbit(a)})
        if votes:
            highest = max(votes.values())
            best = [b for b in votes if votes[b] == highest]
            if highest >= 2 and (keep_ties or len(best) == 1):
                return {v for factor in best for v in product(a, factor)}
    return {x for t in _complete(history) for x in orbit(t)}


class Bank(columns.Library):
    """One shared inference policy for zero, one or two measured sources."""
    def __init__(self, sources, earlier, *, keep_ties=False):
        if len(sources) > 2:
            raise ValueError('Expected at most two factors')
        a, b = [[columns._columns(mask).tolist() for mask in group]
                for group in (sources, earlier)]
        def candidates(c):
            words = predict([m[c] for m in a], [m[c] for m in b], keep_ties=keep_ties)
            return np.asarray(sorted(words), dtype=np.uint32)

        self.patterns = tuple(candidates(c) for c in range(columns.N))

    def _patterns(self):
        yield from self.patterns

    def propose(self, known, values):
        # Try the smaller legal set first. If a pair could still tie, try
        # the full set of separated readings with the original objective.
        columns._observations(known, values)
        if known[..., 1].any():
            raise ValueError('Expected a first vertical probe')
        masks = np.array([_probe(p) for p in self.patterns], dtype=np.uint32)
        return (columns.BITS[:, None] & masks) != 0


def _probe(patterns):
    if len(patterns) < 2 or len(patterns) > 16:
        return columns._best(patterns)
    # Six bits can distinguish sixteen alternatives. Stop once every
    # pair differs on at least one measured site.
    for board in np.array_split(columns.PARITY, 12):
        responses = np.sort(patterns[:, None] & board, axis=0)
        good = np.flatnonzero((responses[1:] != responses[:-1]).all(axis=0))
        if len(good):
            return board[good[0]]
    return columns._best(patterns)


class Station(spectrum_share.Station):
    """Reuse the observation book, with an XOR interpretation of its sources."""
    keep_ties = False

    def _library(self, index):
        factors, earlier = [], []
        if self.received:
            factors.append(columns._decode(self.received))
        for name in ('source', 'second', *(f'target-{j}' for j in range(index))):
            if name in self.book._worlds:
                known, values = self.book.world(name).observations()
                if known.all():
                    dest = earlier if name.startswith('target-') else factors
                    dest.append(values[..., 0] ^ values[..., 1])
        return Bank(factors, earlier, keep_ties=self.keep_ties)


class KeepTies(Station):
    """Post-score comparison. Test all equally corroborated alternatives."""
    keep_ties = True
