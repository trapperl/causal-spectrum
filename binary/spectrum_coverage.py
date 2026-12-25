"""Finish a partially measured axis with a minimum number of fresh resets."""
import numpy as np

import forest130
import read130
import spectrum


def questions(known, priority=None):
    """Partition remaining readings into (command, board) pairs.

    One axis must be complete. The other must have 6, 12 or 18 unknowns
    on every line. A lone remaining board must be universally readable.
    Use World.next_probe for other layouts, which may require repeat readings.
    Priorities use the same nonnegative integer range as forest130.design.
    """
    known = np.asarray(known)
    if known.shape != spectrum.SHAPE or known.dtype != np.bool_:
        raise ValueError('Expected a Boolean 24 by 24 by 2 observation mask')
    weights = (np.ones(spectrum.SHAPE, np.int64) if priority is None
               else np.asarray(priority))
    if (weights.shape != spectrum.SHAPE or weights.dtype.kind not in 'iu'
            or weights.min() < 0 or weights.max() > 100_000_000):
        raise ValueError('Expected one integer priority from 0 to 100000000 per direction')

    axes = np.flatnonzero(~known.all(axis=(0, 1)))
    if not len(axes):
        return ()
    if len(axes) != 1:
        raise spectrum.NeedObservation('Complete one axis first')
    cmd = int(axes[0])
    # Work in physical board coordinates. Horizontal lines run along axis 1.
    axis = 1-cmd
    remaining = ~known[..., cmd]
    counts = remaining.sum(axis=axis)
    if counts[0] not in (6, 12, 18) or not np.all(counts == counts[0]):
        raise spectrum.NeedObservation('No uniform partition into fresh boards')

    probes = []
    if counts[0] == 18:
        # Any readable first six leave twelve, so optimizing this question
        # cannot force an extra reset later. Exclude all known directions.
        _, first, _ = forest130.design((~known)[None], weights[None])
        probes.append((cmd, first[0]))
        remaining &= ~first[0]
    if counts[0] >= 12:
        # Alternate the sorted twelve sites. Between consecutive sites of
        # either color there is a site of the other color, even at the seam.
        # Both halves are therefore nonadjacent and universally readable.
        odd = remaining & (remaining.cumsum(axis=axis) % 2 == 1)
        even = remaining & ~odd
        w = weights[..., cmd]
        prefer_odd = ((w*odd).sum(axis=axis, keepdims=True) >=
                      (w*even).sum(axis=axis, keepdims=True))
        next_board = np.where(prefer_odd, odd, even)
        probes.append((cmd, next_board))
        remaining &= ~next_board
    if not read130.legal(remaining.T if cmd else remaining).all():
        raise spectrum.NeedObservation('The final six sites are not a readable board')
    probes.append((cmd, remaining))
    return tuple(probes)
