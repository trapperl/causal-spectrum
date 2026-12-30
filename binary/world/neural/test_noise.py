"""Synthetic calibration and continuation checks. Pass the compiled .so as argv[1]."""
from hashlib import sha256
import sys

import numpy as np

from noise import Noise


def block(size=16, separated=True):
    a = np.zeros((16, 256), dtype=np.int64)
    for i in range(size):
        a[i, int(separated and i >= size // 2)] = i + 1
    return a


def reject(fn):
    try:
        fn()
    except (ValueError, TypeError):
        return
    raise AssertionError("invalid evidence accepted")


def roundtrip(bank, exe):
    state = bank.state_dict()
    other = Noise(exe)
    other.load_state_dict(state)
    assert bank.stats() == other.stats()
    assert all(bank.groups(i) == other.groups(i) for i in range(48))
    assert other.state_dict() == state
    return other


def calibration(exe, n=24, positives=12, reverse=False):
    bank = Noise(exe)
    for source in range(24):
        for i in range(n):
            table = n - 1 - i if reverse else i
            h = block(separated=table < positives)
            # A single record with many sites is still one view. Half the
            # profiles have only one group: stable but never a positive.
            bank.observe(table, source, h * 100)
            if source == 19 and i == 4:
                bank = roundtrip(bank, exe)
        assert bank.stats()["cutoff_x131072"] == 0
        assert bank.groups(0) is None
        if source < 23:
            assert bank.stats()["completed_panels"] == 0
    assert bank.stats()["pending_panels"] == n
    return roundtrip(bank, exe)


def exercise(exe):
    a = calibration(exe)
    other = calibration(exe, reverse=True)
    assert a.state_dict() == other.state_dict()

    empty = np.zeros((16, 256), dtype=np.uint32)
    full = block()
    one = block(separated=False)
    # Do not fit by counting completed panels alone or by skipping minima.
    for n, pos in ((24, 0), (24, 24), (23, 12), (24, 4), (24, 20)):
        insufficient = calibration(exe, n, pos)
        insufficient.observe(0, 24, full)
        s = insufficient.stats()
        assert s["eligible_panels"] == n and s["positives"] == 4 * pos
        assert s["negatives"] == 4 * (n - pos)
        assert not s["cutoff_x131072"]

    # New intake and all subsequent views use strictly later recordings.
    for src in range(24, 32):
        for i, h in enumerate((full, block(10), block(9), one, full)):
            a.observe(i, src, h)
    s = a.stats()
    assert s["cutoff_x131072"] > 0
    assert s["eligible_panels"] == 24 and s["positives"] == s["negatives"] == 48
    assert s["insufficient_rosters"] == 1 and s["looking_tables"] == 4
    frozen = s["cutoff_x131072"]
    for i, h in ((0, full), (1, block(10)), (3, one), (4, full)):
        a.observe(i, 32, h)
    assert a.stats()["passes"] == 3 and not a.stats()["active_tables"]
    assert a.groups(0) is None
    a = roundtrip(a, exe)

    # A rare contradiction cannot be averaged away by the other 15 members.
    bad = full.copy()
    bad[0] = 0
    bad[0, 255] = 1
    partial = full.copy()
    partial[15] = 0
    a.observe(0, 33, partial)
    a.observe(1, 33, block(10))
    a.observe(3, 33, one)
    a.observe(4, 33, bad)
    assert a.stats()["rejected"] == 1
    assert a.groups(4) is None
    a = roundtrip(a, exe)
    a.observe(0, 34, full)  # last missing member from first confirmation
    a.observe(1, 34, block(10))
    a.observe(3, 34, one)
    assert a.groups(0) is None
    assert a.groups(1) == (0,) * 5 + (1,) * 5 + tuple(range(2, 8))
    a.observe(0, 35, full)
    a.observe(3, 35, one)
    assert a.groups(0) == (0,) * 8 + (1,) * 8
    assert a.stats()["promoted"] == 2
    a = roundtrip(a, exe)
    a.observe(0, 36, bad)
    assert a.groups(0) is None and a.stats()["revoked"] == 1
    for src in range(36, 40):
        a.observe(3, src, one)
    assert a.groups(3) is None and a.stats()["abstentions"] == 1
    assert a.stats()["cutoff_x131072"] == frozen
    a = roundtrip(a, exe)
    state = a.state_dict()
    # Per-table reuse, reversed time, invalid shape, range and serialization.
    for table, src, h in (
            (3, 39, one), (0, 35, full), (48, 40, full), (1, -1, full),
            (0, 40, empty[:-1]), (0, 40, full.astype(np.float32)),
            (0, 40, -full), (1, 40, empty + 65536)):
        reject(lambda: a.observe(table, src, h))
    reject(lambda: a.groups(-1))
    assert a.state_dict() == state
    for data in (b"bad", state["data"][:-1], state["data"] + b"x"):
        reject(lambda: a.load_state_dict(dict(state, data=data)))
        reject(lambda: a.load_state_dict(dict(state, data=data, sha256=sha256(data).digest())))
    assert a.state_dict() == state

    waiting = Noise(exe)
    for src in range(8):
        waiting.observe(0, src, full)
    for src in range(8, 8 + 256):
        waiting.observe(0, src, partial)
    assert waiting.stats()["expired"] == 1 and waiting.groups(0) is None
    assert not waiting.stats()["completed_panels"]
    print("training-source noise fixtures passed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_noise.py PATH_TO_NOISE_SO")
    exercise(sys.argv[1])
