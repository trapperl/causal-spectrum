"""Optimistic storage bounds for disjoint, literal BF16 block dictionaries.

A collision can only credit extra reuse. No fingerprints leave memory.
"""
from collections import Counter

import numpy as np

SMALL, LARGE = 32, 128
SEED = 182
CHUNK_BITS = 40
PAGE = 1 << 16
MAX_BUCKET = 1 << 26


def _stats(length, total, distinct, unseen=0):
    if not 0 <= distinct <= total - unseen <= total:
        raise ValueError("invalid fingerprint coverage")
    return dict(words_per_block=length, occurrences=total, distinct_at_least=distinct,
                excess_at_most=total-distinct, savings_at_most=2*length*(total-distinct),
                untracked=unseen)


def _distinct(a):
    if not len(a):
        return 0
    a.sort()
    return 1 + int(np.count_nonzero(a[1:] != a[:-1]))


class ChunkKeys:
    """Store 40 bits per key with eight bits implicit in the bucket number.

    Four bytes per occurrence plus up to one partially used page per bucket.
    A severely skewed bucket has a cap. Charge all untracked occurrences as
    potential repeats. This maintains the bound even for adversarial inputs.
    """

    def __init__(self, length):
        self.length = length
        self.pages = [[] for _ in range(256)]
        self.counts = [0]*256
        self.total = 0

    def add(self, keys):
        a = keys.ravel()
        if self.pages is None or a.dtype != np.uint64:
            raise ValueError("need unsigned keys and an open counter")
        self.total += len(a)
        slots = a.astype(np.uint8)
        ends = np.bincount(slots, minlength=256).cumsum().tolist()
        order = slots.argsort(kind="stable")
        data = (a >> 8).astype(np.uint32)[order]
        start = 0
        for i, end in enumerate(ends):
            n = self.counts[i]
            limit = min(end, start + MAX_BUCKET - n)
            while start < limit:
                pos = n % PAGE
                if not pos:
                    self.pages[i].append(np.empty(PAGE, np.uint32))
                size = min(limit-start, PAGE-pos)
                self.pages[i][-1][pos:pos+size] = data[start:start+size]
                start += size
                n += size
            self.counts[i] = n
            start = end

    def finish(self, check):
        if self.pages is None:
            raise ValueError("already counted")
        distinct = 0
        for i, n in enumerate(self.counts):
            if n:
                check()
                pieces = self.pages[i]
                pieces[-1] = pieces[-1][:(n-1) % PAGE + 1]
                distinct += _distinct(np.concatenate(pieces))
                pieces.clear()
        self.pages = None
        return _stats(self.length, self.total, distinct, self.total-sum(self.counts))


def geometry(shapes):
    """Counts include both orientations. Norms remain literal."""
    vectors = Counter()
    fixed, matrices = 0, 0
    for shape in shapes:
        if not shape or min(shape) <= 0:
            raise ValueError("invalid tensor size")
        if len(shape) == 1:
            fixed += 2*shape[0]
        else:
            h, w = shape
            if min(shape) <= LARGE or h % LARGE or w % LARGE:
                raise ValueError("expected whole vectors longer than and divisible by 128")
            vectors[w] += h
            vectors[h] += w
            matrices += 2*h*w
    if not matrices:
        raise ValueError("no matrices")
    return vectors, matrices, fixed


def count_storage(shapes):
    """Upper bound for saved keys, page tails and one bucket sort input.

    This deliberately double counts a partially used last page and a sort
    buffer. Source slices, masks, lookup tables and runtime are separate.
    """
    vectors, matrices, _ = geometry(shapes)
    chunks = matrices//SMALL + matrices//LARGE
    payload = 4*chunks
    tail = 2*256*PAGE*4
    vector_arrays = sum(vectors.values())*2*8
    staging = MAX_BUCKET*4
    return dict(chunks=chunks, chunk_bytes=payload, tail_bytes_at_most=tail,
                vector_bytes=vector_arrays, largest_sort_input=staging,
                count_arrays_at_most=payload+tail+vector_arrays+staging)


class Functions:
    """The same lookup and positional weights apply across all tensors and axes."""

    def __init__(self, width):
        rng = np.random.default_rng(SEED)
        self.lookup = rng.bit_generator.random_raw(1 << 15)
        self.position = rng.bit_generator.random_raw(width)


def batch_keys(x, offset, first, fn):
    """Full-width, row-aligned slice. Use the original column signs for every slice."""
    h, w = x.shape
    if (x.dtype != np.uint16 or not x.flags.c_contiguous or not h or not w
            or h % LARGE or w % LARGE or offset < 0 or offset % LARGE
            or first.shape != (w,) or first.dtype != np.uint16):
        raise ValueError("unaligned scan slice")
    # The first sign fixes the global sign of an ordered vector, including -0.
    # Exact sign inverses normalize identically. Use uint64 modular arithmetic.
    signed_rows = np.einsum("ij,j->i", x ^ (x[:, :1] & 0x8000), fn.position[:w],
                            dtype=np.uint64)
    signed_cols = np.einsum("ij,i->j", x ^ (first & 0x8000), fn.position[offset:offset+h],
                            dtype=np.uint64)

    # Addition of the per-magnitude labels is invariant under permutations
    # and every independent sign flip. The complete sum is order-independent.
    mapped = fn.lookup[x & 0x7fff]
    across = mapped.reshape(h, w//SMALL, SMALL).sum(axis=2, dtype=np.uint64)
    along = mapped.reshape(h//SMALL, SMALL, w).sum(axis=1, dtype=np.uint64)
    del mapped
    wide = across.reshape(h, w//LARGE, LARGE//SMALL).sum(axis=2, dtype=np.uint64)
    tall = along.reshape(h//LARGE, LARGE//SMALL, w).sum(axis=1, dtype=np.uint64)
    rows = wide.sum(axis=1, dtype=np.uint64)
    cols = tall.sum(axis=0, dtype=np.uint64)
    return (signed_rows, rows), (signed_cols, cols), across, along, wide, tall


def estimate(fixed, matrices, signed, flexible, chunks, limit):
    """Over-credit every possible saved block, including overlapping choices."""
    groups = {}
    for name, collection in (("ordered_vectors", signed), ("permuted_vectors", flexible),
                             ("aligned_chunks", chunks)):
        value = sum(item["savings_at_most"] for item in collection)
        groups[name] = dict(by_length=collection, savings_at_most=min(value, matrices))
    optimistic = min(matrices, groups["permuted_vectors"]["savings_at_most"]
                     + groups["aligned_chunks"]["savings_at_most"])
    floor = fixed + matrices - optimistic
    return dict(**groups, matrix_bytes=matrices, fixed_bytes=fixed, total_bytes=fixed+matrices,
                mixed_savings_at_most=optimistic, mixed_bytes_at_least=floor,
                byte_limit=limit, shortfall_at_least=max(0, floor-limit),
                excluded_for_this_family=floor > limit)


class Survey:
    """Pool each length globally across matrices, layers and both orientations."""

    def __init__(self, shapes):
        self.shapes = dict(shapes)
        self.counts, self.matrices, self.fixed = geometry(self.shapes.values())
        self.fn = Functions(max(self.counts))
        self.vectors = {n: np.empty((2, size), dtype=np.uint64)
                        for n, size in self.counts.items()}
        self.seen = Counter()
        self.small, self.large = ChunkKeys(SMALL), ChunkKeys(LARGE)

    def _vectors(self, width, pair):
        start = self.seen[width]
        n = len(pair[0])
        for array, keys in zip(self.vectors[width], pair, strict=True):
            array[start:start+n] = keys
        self.seen[width] += n

    def matrix(self, name, batches, check):
        h, w = self.shapes.pop(name)
        cols = np.zeros((2, w), dtype=np.uint64)
        offset = 0
        for x in batches:
            check()
            if x.ndim != 2 or x.shape[1] != w or offset + len(x) > h:
                raise ValueError("matrix slice size")
            if not offset:
                first = x[0].copy()
            row, part, across, along, wide, tall = batch_keys(x, offset, first, self.fn)
            self._vectors(w, row)
            cols[0] += part[0]
            cols[1] += part[1]
            self.small.add(across)
            self.small.add(along)
            self.large.add(wide)
            self.large.add(tall)
            offset += len(x)
            del row, part, across, along, wide, tall
        if offset != h:
            raise ValueError("incomplete matrix")
        self._vectors(h, cols)

    def finish(self, limit, check):
        if self.seen != self.counts or any(len(s) == 2 for s in self.shapes.values()):
            raise ValueError("missing vectors")
        signed, flexible = [], []
        for width, pair in sorted(self.vectors.items()):
            check()
            signed.append(_stats(width, len(pair[0]), _distinct(pair[0])))
            flexible.append(_stats(width, len(pair[1]), _distinct(pair[1])))
        chunks = []
        for counter in (self.small, self.large):
            if counter.total * counter.length != self.matrices:
                raise ValueError("incomplete chunk coverage")
            chunks.append(counter.finish(check))
        return estimate(self.fixed, self.matrices, signed, flexible, chunks, limit)
