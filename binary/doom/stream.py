"""Lossless, streaming local recordings. No pickles, game internals or asset paths."""

from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .engine import RGB_SHAPE, PCM_SHAPE

STATUSES = {"playing", "exit", "death", "timeout", "ambiguous", "cut"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(encode(obj) + "\n", encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def recording(path, info):
    """Write one independent, restartable episode. Never expose a partial recording."""
    tmp = path.with_suffix(".part")
    if info.get("map") != "E1M1":
        raise ValueError("Only E1M1 recordings are supported")
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0) as f:
        f.write((encode(dict(info, format="CS-E1M1-1")) + "\n").encode())
        ended = False
        last = None

        def append(tic, obs, action, status):
            nonlocal ended, last
            if status not in STATUSES:
                raise ValueError("Invalid status")
            frame, pcm = obs
            if ended or (last is not None and tic != last + 4):
                raise ValueError("Out of sequence recording")
            if (frame.shape != RGB_SHAPE or frame.dtype != np.uint8
                    or pcm.shape != PCM_SHAPE or pcm.dtype != np.int16):
                raise ValueError("Unexpected sensor payload")
            last = tic
            ended = status != "playing"
            # The time stamps refer to the end of the PRE-action observation.
            # Status and the actual action are labels, never given to the encoder.
            f.write((encode([tic, sorted(action), status]) + "\n").encode())
            f.write(frame.tobytes())
            f.write(pcm.astype("<i2", copy=False).tobytes())

        yield append
        if not ended:
            raise ValueError("Unfinished recording")
    tmp.replace(path)


def _header(f):
    data = json.loads(f.readline(4096))
    if data["format"] != "CS-E1M1-1" or data["map"] != "E1M1":
        raise ValueError("Unknown recording format or map")
    return data


def header(path):
    with gzip.open(path, "rb") as f:
        return _header(f)


def packets(path):
    """Yield (tic, (RGB, stereo), actual buttons, following status) in time order."""
    with gzip.open(path, "rb") as f:
        _header(f)
        last = None
        while True:
            tic, action, status = json.loads(f.readline(4096))
            if last is not None and tic != last + 4:
                raise ValueError("Missing or duplicate packet")
            if status not in STATUSES:
                raise ValueError("Invalid terminal label")
            last = tic
            rgb = np.frombuffer(f.read(240 * 320 * 3), dtype=np.uint8).reshape(RGB_SHAPE)
            pcm = np.frombuffer(f.read(2520 * 2 * 2), dtype="<i2").reshape(PCM_SHAPE)
            yield tic, (rgb, pcm), tuple(action), status
            if status != "playing":
                # Also forces gzip to check the CRC.
                if f.read(1):
                    raise ValueError("Data after final packet")
                break
