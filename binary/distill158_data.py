"""158 data kernels. No filesystem access to photos or models in this module.

Input consists of C-order grayscale uint8 64x64 images as in faces/cut.py.
Outputs alternate left window, horizontally reflected right window, per image.
Tile bits are packed in row-major order from the low bit, omitting hidden tiles
for the full visible word. The caller owns split isolation and tie ordering.
"""

from array import array
import ctypes as ct
from pathlib import Path

_PHOTO = 4096
_lib = None


def load(path):
    """Bind the local C++17 shared object once."""
    global _lib
    lib = ct.CDLL(str(Path(path).resolve()))
    ptr, size = ct.c_void_p, ct.c_size_t
    for name, args, result in (
        ("groups", [ptr, ct.c_uint32, ptr, size, ptr], ct.c_int),
        ("mask", [ptr, size, ct.c_int], None),
        ("visible", [ptr, size, ptr, ptr], None),
        ("addresses", [ptr, size, ptr], None),
        ("targets", [ptr, size, ptr], None),
        ("nearest", [ptr, ptr, size, ptr, size, ptr], ct.c_int),
    ):
        fn = getattr(lib, "d158_" + name)
        fn.argtypes = args
        fn.restype = result
    if array("I").itemsize != 4:
        raise RuntimeError("32-bit unsigned int required for teacher bank")
    _lib = lib


def _images(data):
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("expected contiguous grayscale image bytes")
    n, rem = divmod(len(data), _PHOTO)
    if rem or n >= 1 << 32:
        raise ValueError("expected whole uint8 64x64 images")
    if isinstance(data, bytearray):
        data = (ct.c_ubyte * len(data)).from_buffer(data)
    return data, n


def _words(values):
    # array('I') checks unsigned width instead of wrapping like a ctypes cast.
    packed = array("I")
    packed.extend(values)
    return (ct.c_uint32 * len(packed)).from_buffer(packed)


def groups(data, links=()):
    """Least zero-based source index in the linked component, for every input."""
    src, n = _images(data)
    indices = []
    for i, j in links:
        if not (type(i) is type(j) is int and 0 <= i < n and 0 <= j < n):
            raise ValueError("invalid original index in known links")
        indices.extend((i, j))
    out = (ct.c_uint32 * n)()
    rc = _lib.d158_groups(src, n, _words(indices), len(indices)//2, out)
    if rc != 0:
        raise RuntimeError(("thumbnail grouping failure", rc))
    return out[:]


def masked(data, invert=False):
    """Make a copy with all covered bytes zeroed, or changed to 255 minus byte."""
    result = bytearray(data)
    src, n = _images(result)
    _lib.d158_mask(src, n, int(bool(invert)))
    return bytes(result)


def visible(data):
    """Independent of all hidden tiles. Return (32-bit words, 8-bit addresses)."""
    src, n = _images(data)
    words = (ct.c_uint32 * (2*n))()
    codes = (ct.c_ubyte * (2*n))()
    _lib.d158_visible(src, n, words, codes)
    return words[:], codes[:]


def words(data):
    """Standalone teacher input path, with no student routing work."""
    src, n = _images(data)
    out = (ct.c_uint32 * (2*n))()
    _lib.d158_visible(src, n, out, None)
    return out[:]


def addresses(data):
    """Standalone student input path reading only its eight tiles."""
    src, n = _images(data)
    codes = (ct.c_ubyte * (2*n))()
    _lib.d158_addresses(src, n, codes)
    return codes[:]


def targets(data):
    """Evaluator/fit-only path. Return four-bit outcomes, never visible inputs."""
    src, n = _images(data)
    out = (ct.c_ubyte * (2*n))()
    _lib.d158_targets(src, n, out)
    return out[:]


def prepared(ref_words, ref_targets):
    """Fit-only bank in the supplied tie order, 4+1 bytes per record, no index."""
    bank = _words(ref_words)
    labels = bytes(ref_targets)
    if len(labels) != len(bank) or len(bank) < 31 or max(labels) > 15:
        raise ValueError("expected at least 31 paired references with 4-bit labels")

    def predict(query_words):
        queries = _words(query_words)
        out = (ct.c_ubyte * (16*len(queries)))()
        rc = _lib.d158_nearest(bank, labels, len(bank), queries, len(queries), out)
        if rc != 0:
            raise RuntimeError(("integer nearest-neighbor failure", rc))
        raw = bytes(out)
        return [tuple(raw[i:i+16]) for i in range(0, len(raw), 16)]

    return predict


def nearest(ref_words, ref_targets, query_words):
    """One batch from an already ordered, fold-excluded reference sequence."""
    return prepared(ref_words, ref_targets)(query_words)


def checks():
    """Public synthetic inputs only. Check against independent scalar definitions."""
    from random import Random

    def require(ok, reason):
        if not ok:
            raise AssertionError(reason)

    # Exact threshold, threshold+1, transitive, known and mirror-only links.
    delta = bytes([6])*(_PHOTO-1) + bytes([7])
    patch = bytes(255 if i < 20 and j < 20 else 0 for i in range(64) for j in range(64))
    flip = b"".join(patch[i:i+64][::-1] for i in range(0, _PHOTO, 64))
    bottom = b"".join(patch[i:i+64] for i in range(_PHOTO-64, -1, -64))
    fixtures = b"".join(bytes([v])*_PHOTO for v in (0, 2, 4)) + delta + patch + flip + bottom + patch
    require(groups(fixtures) == [0, 0, 0, 3, 4, 4, 6, 4], "thumbnail, mirror or transitivity")
    require(groups(fixtures, [(5, 3), (6, 2)]) == [0, 0, 0, 3, 3, 3, 0, 3], "known source links")

    rng = Random(1580502)
    data = bytes(_PHOTO) + rng.randbytes(_PHOTO*7)
    cover = {(2, 2), (2, 3), (3, 2), (3, 3)}
    ring = {(1, 2), (1, 3), (2, 1), (2, 4), (3, 1), (3, 4), (4, 2), (4, 3)}

    def scalar(source):
        w, u, y = [], [], []
        for base in range(0, len(source), _PHOTO):
            rows = [source[base+64*i:base+64*i+64] for i in range(20, 44)]
            for window in ([s[4:28] for s in rows], [s[36:60][::-1] for s in rows]):
                signs = {}
                for r in range(6):
                    for c in range(6):
                        tile = [s[4*c:4*c+4] for s in window[4*r:4*r+4]]
                        left = sum(sum(row[:2]) for row in tile)
                        right = sum(sum(row[2:]) for row in tile)
                        signs[r, c] = int(left > right)

                def pack(coords):
                    return sum(signs[pos] << j for j, pos in enumerate(sorted(coords)))

                w.append(pack(set(signs) - cover))
                u.append(pack(ring))
                y.append(pack(cover))
        return w, u, y

    w, u, y = scalar(data)
    require(visible(data) == (w, u) and words(data) == w and addresses(data) == u
            and targets(data) == y,
            "visible, student or target packing")
    clean, changed = masked(data), masked(data, invert=True)
    require(targets(clean) == [0]*len(y) and targets(changed) == scalar(changed)[2] != y,
            "changing hidden bytes must exercise the evaluator")
    require(sum(x != z for x, z in zip(data, changed)) == 128*(len(data)//_PHOTO),
            "changed pixel count")
    for copy in (clean, changed):
        require(visible(copy) == (w, u) and words(copy) == w and addresses(copy) == u,
                "leakage through extraction")

    def check_bank(bank, labels, queries):
        pred = prepared(bank, labels)
        expected = []
        for q in queries:
            order = sorted(range(len(bank)), key=lambda j: ((bank[j]^q).bit_count(), j))
            counts = [1]*16
            for j in order[:31]:
                counts[labels[j]] += 1
            expected.append(tuple(counts))
        require(pred(queries) == expected == nearest(bank, labels, queries),
                "teacher distance, tie order or smoothing")
        require(all(sum(row) == 47 for row in expected), "teacher denominator")

    check_bank([0]*31, [15]*31, [0, 2**32-1])
    check_bank([1]*40 + [0]*4, [i % 16 for i in range(44)], [0, 1, 2**32-1])
    check_bank([rng.getrandbits(32) for _ in range(173)], [rng.randrange(16) for _ in range(173)], w)

    for fn, args in ((visible, (b"x",)), (groups, (data, [(0, 8)])),
                     (prepared, ([0]*30, [0]*30)), (prepared, ([0]*31, [16]*31)),
                     (prepared, ([1 << 32]*31, [0]*31)), (prepared, ([-1]*31, [0]*31))):
        try:
            fn(*args)
        except (ValueError, OverflowError):
            continue
        raise AssertionError("invalid input accepted")
