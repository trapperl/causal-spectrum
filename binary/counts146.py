"""Lossless, independently decodable blocks for the counts in picture_memory.

One block covers consecutive styles of one class. Each row is one position
within one style. Save only its nonempty 10-bit contexts. Both formats use
the same row lengths, sorted codes, priors and count widths. The second
factors equal (seen, inked) updates into a block-local dictionary. Never
replace a pair by its reduced fraction, or its prior by another row's prior.
"""

from struct import Struct
import zlib

import numpy as np

LEVELS = (0, 2, 4, 7, 10)
WIDTH = 1 << LEVELS[-1]
# Version, label, first style, styles, pixels, entries, count width, ID width.
HEADER = Struct("<4sIIIIIIB")
FRAME = Struct("<II")


def width(top):
    return 1 if top < 256 else 2 if top < 65536 else 4


def levels(seen, ink):
    """Yield the original leaves, then exact low-bit marginals, in reverse."""
    yield LEVELS[-1], seen, ink
    for bits in reversed(LEVELS[:-1]):
        def reduce(x):
            return x.reshape(len(x), -1, 1 << bits).sum(axis=1, dtype=np.int32)
        seen, ink = reduce(seen), reduce(ink)
        yield bits, seen, ink


def _validate(seen, ink, often):
    if (seen.shape != ink.shape or seen.ndim != 2 or seen.shape[1] != WIDTH
            or often.ndim != 1 or not len(often) or not len(seen) or len(seen) % len(often)
            or any(a.dtype.kind not in "iu" for a in (seen, ink, often))
            or np.any(ink < 0) or np.any(ink > seen) or np.any(often > 2**31-1)
            or not np.array_equal(seen.sum(1), np.repeat(often, len(seen)//len(often)))):
        raise ValueError("invalid counts or style frequencies")


def encode(seen, ink, often, label=0, first=0):
    """Yield the plain and dictionary encodings, including compressed frames."""
    _validate(seen, ink, often)
    pos = np.flatnonzero(seen)
    sizes = np.count_nonzero(seen, axis=1)
    n, k = seen.ravel()[pos], ink.ravel()[pos]
    b = width(int(n.max(initial=0)))
    shared = (often.astype("<u4").tobytes() + sizes.astype("<u2").tobytes()
              + (pos % WIDTH).astype("<u2").tobytes())

    def frame(mode, count, id_bytes, payload):
        header = HEADER.pack(b"CS14", label, first, len(often), len(seen)//len(often),
                             count, b, id_bytes)
        body = header + shared + payload
        compressed = zlib.compress(body, 1)
        record = FRAME.pack(len(compressed), zlib.crc32(body)) + compressed
        return mode, record, dict(bytes=len(record), uncompressed=len(body), leaves=len(pos),
                                  entries=count, id_width=id_bytes, count_width=b)

    dtype = f"<u{b}"
    yield frame("sparse", len(pos), 0, n.astype(dtype).tobytes() + k.astype(dtype).tobytes())
    pairs, ids = np.unique((n.astype(np.uint64) << 32) | k.astype(np.uint64), return_inverse=True)
    d = width(max(0, len(pairs)-1))
    yield frame("shared", len(pairs), d, (pairs >> 32).astype(dtype).tobytes()
                + pairs.astype(dtype).tobytes() + ids.astype(f"<u{d}").tobytes())


def decode(stream):
    """Read one frame from a local archive, returning None at clean EOF."""
    head = stream.read(FRAME.size)
    if not head:
        return None
    if len(head) != FRAME.size:
        raise ValueError("short frame header")
    size, checksum = FRAME.unpack(head)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("short frame")
    body = zlib.decompress(data)
    if zlib.crc32(body) != checksum:
        raise ValueError("bad checksum")
    magic, label, first, units, pixels, entries, b, d = HEADER.unpack_from(body)
    if magic != b"CS14" or b not in (1, 2, 4) or d not in (0, 1, 2, 4):
        raise ValueError("bad block header")
    offset = HEADER.size

    def take(count, itemsize):
        nonlocal offset
        a = np.frombuffer(body, f"<u{itemsize}", count=count, offset=offset)
        offset += count*itemsize
        return a

    often = take(units, 4)
    rows = units*pixels
    lengths = take(rows, 2)
    total = int(lengths.sum())
    codes = take(total, 2)
    if np.any(codes >= WIDTH) or np.any(lengths > WIDTH) or (not d and entries != total):
        raise ValueError("invalid context keys")
    pos = np.repeat(np.arange(rows), lengths.astype(np.intp))*WIDTH + codes
    if np.any(pos[1:] <= pos[:-1]):
        raise ValueError("duplicate or unsorted context")
    n, k = take(entries, b), take(entries, b)
    if d:
        ids = take(total, d)
        if np.any(ids >= entries):
            raise ValueError("invalid table index")
        n, k = n[ids], k[ids]
    if offset != len(body) or np.any(n == 0):
        raise ValueError("invalid payload")
    seen = np.zeros((rows, WIDTH), dtype=np.int32)
    ink = np.zeros_like(seen)
    seen.ravel()[pos], ink.ravel()[pos] = n, k
    _validate(seen, ink, often)
    return label, first, often, seen, ink
