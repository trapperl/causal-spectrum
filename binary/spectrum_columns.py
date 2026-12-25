"""Compose measured XOR columns, and design one probe to tell the candidates apart."""
from itertools import combinations, islice

import numpy as np

import spectrum


N = spectrum.N
READINGS = 6
SHIFTS = (0, 6, 12, 18)
BITS = np.uint32(1) << np.arange(N, dtype=np.uint32)


def _placements():
    """All 24,752 cyclic six-site sets with no adjacent origins, in row order."""
    # Subtracting 0,1,...,5 from separated sites gives a plain six-subset.
    # Drop the sets with both 0 and 23 to enforce separation across the seam.
    sites = np.array(list(combinations(range(N-READINGS+1), READINGS)), dtype=np.uint8)
    sites += np.arange(READINGS, dtype=np.uint8)
    sites = sites[(sites[:, 0] != 0) | (sites[:, -1] != N-1)]
    return np.bitwise_or.reduce(BITS[sites], axis=1)


PLACEMENTS = _placements()
# Bound probe work for the baseline that learns a growing bank of columns.
EVEN = BITS[::2].sum(dtype=np.uint32)
PARITY = PLACEMENTS[((PLACEMENTS & EVEN) == 0) | ((PLACEMENTS & ~EVEN) == 0)]


def _columns(mask):
    """Pack each column as a 24-bit integer with row zero at the low bit."""
    return np.bitwise_or.reduce(BITS[:, None] * mask, axis=0)


def _observations(known, values):
    known, values = np.asarray(known), np.asarray(values)
    for arr in (known, values):
        if (arr.shape != spectrum.SHAPE or arr.dtype.kind not in 'bui'
                or ((arr != 0) & (arr != 1)).any()):
            raise ValueError('Expected two binary 24 by 24 by 2 arrays')
    if not known[..., 0].all():
        raise spectrum.NeedObservation('Measure every horizontal direction first')
    return known.astype(bool, copy=False), values.astype(bool, copy=False)


def _best(patterns):
    """Maximize minimum Hamming distance, pairs separated, then total distance."""
    if len(patterns) < 2:
        return PLACEMENTS[0]
    # All candidates XOR with the same horizontal signs. Comparing relation
    # masks is equivalent to comparing their predicted vertical directions.
    # For more than 16 patterns restrict to the 1,848 same-parity boards.
    # Batch at most 28 pairs at once. Even 2**24 patterns cannot overflow
    # int64 totals (six times the number of unordered pairs is below 2**50).
    boards = PLACEMENTS if len(patterns) <= 16 else PARITY
    smallest = np.full(len(boards), READINGS, dtype=np.uint8)
    separated = np.zeros(len(boards), dtype=np.int64)
    total = np.zeros_like(separated)
    differences = (a ^ b for a, b in combinations(patterns, 2))
    while batch := list(islice(differences, 28)):
        distances = np.bitwise_count(boards & np.asarray(batch)[:, None])
        np.minimum(smallest, distances.min(axis=0), out=smallest)
        separated += (distances != 0).sum(axis=0)
        total += distances.sum(axis=0, dtype=np.int64)
    tied = np.flatnonzero(smallest == smallest.max())
    tied = tied[separated[tied] == separated[tied].max()]
    return boards[tied[total[tied].argmax()]]


def _rotations(mask):
    for k in SHIFTS:
        yield ((mask << k) | (mask >> (N-k))) & ((1 << N)-1)


def _decode(packet):
    return spectrum._unpack(spectrum._open(spectrum.RULE, packet), (N, N))


class Library:
    """Keep imported packets separate from locally measured columns."""

    def __init__(self):
        self._packets = set()
        self._local = [set() for _ in range(N)]

    def add(self, packet):
        _decode(packet)  # Validate format, length and integrity before mutation.
        self._packets.add(packet)

    def discard(self, packet):
        self._packets.discard(packet)

    def add_columns(self, mask, columns):
        """Add fully measured relation columns at their original x coordinates.

        The caller supplies the Boolean horizontal XOR vertical mask and
        explicitly indicates which complete columns were observed directly.
        """
        mask, columns = np.asarray(mask), np.asarray(columns)
        if (mask.shape != (N, N) or mask.dtype != np.bool_ or
                columns.shape != (N,) or columns.dtype != np.bool_):
            raise ValueError('Expected a Boolean relation mask and column selector')
        packed = _columns(mask)
        for j in np.flatnonzero(columns):
            self._local[j].add(min(_rotations(int(packed[j]))))

    def _patterns(self):
        # Deduplicate by entire 24-bit pattern, independently in each column.
        # Sorting makes even the fallback prediction independent of packet order.
        packets = [_columns(_decode(packet)) for packet in self._packets]
        for j, local in enumerate(self._local):
            masks = local.union(int(p[j]) for p in packets)
            rotated = {rot for m in masks for rot in _rotations(m)}
            yield np.asarray(sorted(rotated), dtype=np.uint32)

    def propose(self, known, values):
        """Return the first vertical probe after horizontal calibration."""
        known, _ = _observations(known, values)
        if known[..., 1].any():
            raise ValueError('Expected a first vertical probe')
        masks = np.asarray([_best(col) for col in self._patterns()], dtype=np.uint32)
        return (BITS[:, None] & masks) != 0

    def infer(self, known, values):
        """Return a detached map and per-column counts of distinct viable masks.

        A count other than one signals missing or ambiguous support. In those
        columns a forced guess uses the least contradictory mask, breaking ties
        by smallest packed integer. With no packet predict equal directions.
        The caller decides whether such guesses may be used for planning.
        """
        known, values = _observations(known, values)
        checks = _columns(known[..., 1])
        relations = _columns(values[..., 0] ^ values[..., 1])
        selected = np.zeros(N, dtype=np.uint32)
        counts = np.zeros(N, dtype=np.int64)
        for j, patterns in enumerate(self._patterns()):
            if len(patterns):
                errors = np.bitwise_count((patterns ^ relations[j]) & checks[j])
                counts[j] = np.count_nonzero(errors == 0)
                selected[j] = patterns[errors.argmin()]
        links = values.copy()
        predicted = values[..., 0] ^ ((BITS[:, None] & selected) != 0)
        links[..., 1] = np.where(known[..., 1], values[..., 1], predicted)
        return links, counts
