"""Integer shared-context evidence, one update per training source and block.

The shared library is built from noise.cpp. No files or network are accessed by
the learner. Each table index must keep the same block and future question.
A source ordinal is an ordering guard and is never an input coordinate.
"""
import ctypes as ct
from hashlib import sha256
import operator
from pathlib import Path
from weakref import finalize

import numpy as np


_NAMES = (
    "sources updates rosters insufficient_rosters completed_panels no_reference "
    "no_prefix expired passes abstentions promoted rejected revoked "
    "cutoff_x131072 eligible_panels positives negatives need_panels need_positives "
    "need_negatives screening_tables looking_tables confirming_tables active_tables "
    "pending_panels last_source"
).split()
_CAP = 8 << 20
_U = ct.c_uint32
_L = ct.c_uint64
_P = ct.c_void_p


def _index(value, limit):
    n = operator.index(value)
    if not 0 <= n < limit:
        raise ValueError("out of range table or source")
    return n


def _bridge(path):
    lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    for name, args, result in (
        ("new", [], _P),
        ("free", [_P], None),
        ("observe", [_P, _U, _U, _P], ct.c_int),
        ("groups", [_P, _U, ct.POINTER(_U)], ct.c_int),
        ("stats", [_P, ct.POINTER(_L), _U], ct.c_int),
        ("save", [_P, _P, _U], _U),
        ("load", [ct.c_char_p, _U], _P),
    ):
        fn = getattr(lib, "cs173_" + name)
        fn.argtypes = args
        fn.restype = result
    return lib


class Noise:
    """Single-writer training state. Query groups before observing a source."""

    def __init__(self, exe):
        self._lib = _bridge(exe)
        self._ptr = self._lib.cs173_new()
        if not self._ptr:
            raise MemoryError("cannot allocate evidence bank")
        self._owner = finalize(self, self._lib.cs173_free, self._ptr)

    def observe(self, table, source, counts):
        """Commit all sites in this recording at once. Empty rows omit votes."""
        table = _index(table, 48)
        source = _index(source, 1 << 32)
        x = np.asarray(counts)
        if (x.shape != (16, 256) or x.dtype.kind not in "iu" or
                x.min() < 0 or x.max() > 1 << 20):
            raise ValueError("expected a nonnegative integer 16x256 histogram")
        x = np.require(x, dtype=np.uint32, requirements=["C", "A"])
        if not self._lib.cs173_observe(self._ptr, table, source, x.ctypes.data):
            raise ValueError("duplicate, out-of-order or oversized source histogram")

    def groups(self, table):
        """None while collecting, abstaining, confirming or after withdrawal."""
        ids = (_U * 16)()
        if self._lib.cs173_groups(self._ptr, _index(table, 48), ids):
            return tuple(ids)
        return None

    def stats(self):
        """Pending comparisons enter the window at the next source boundary."""
        values = (_L * len(_NAMES))()
        if not self._lib.cs173_stats(self._ptr, values, len(values)):
            raise RuntimeError("cannot read noise diagnostics")
        return dict(zip(_NAMES, values))

    def state_dict(self):
        buf = ct.create_string_buffer(_CAP)
        size = self._lib.cs173_save(self._ptr, buf, len(buf))
        if not size:
            raise RuntimeError("cannot save noise bank")
        data = buf[:size]
        return {"version": 1, "data": data, "sha256": sha256(data).digest()}

    def load_state_dict(self, state):
        """Only swap the live instance after full validation of the snapshot."""
        data = state.get("data")
        if (state.get("version") != 1 or type(data) is not bytes or
                not 0 < len(data) <= _CAP or sha256(data).digest() != state.get("sha256")):
            raise ValueError("invalid noise snapshot")
        ptr = self._lib.cs173_load(data, len(data))
        if not ptr:
            raise ValueError("malformed noise bank")
        self._owner()
        self._ptr = ptr
        self._owner = finalize(self, self._lib.cs173_free, ptr)
