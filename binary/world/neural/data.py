"""Read one aligned recording at a time from the local 173 training prefix."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

if __package__ and '.' in __package__:
    from ..grow import continuous
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from grow import continuous


CUTS = (128, 1200)
HORIZONS = (1, 4, 8, 16)
PAST = 16
TEXT = 256
check = continuous.check


def _read(src, start, count, size):
    buf = os.pread(src.fileno(), count * size, start * size)
    check(len(buf) == count * size, 'incomplete recording')
    return buf


class Tape:
    def __init__(self, directory, index, captions):
        base = self._base = continuous.Tape(directory, index, captions, caption_cuts=CUTS)
        self.rgb, self.pcm = base.rgb, base.pcm
        self.ends = tuple(base.ends)
        self.captions = tuple(base.captions)
        # Bind the private cursor to the prefix metadata, caption protocol and
        # media identity. Hashing whole files would read the forbidden tail.
        identity = json.dumps([base.digest, base._media, CUTS], separators=(',', ':'))
        self.digest = hashlib.sha256(b'neural-173\0' + identity.encode()).hexdigest()

    def __len__(self):
        return len(self.captions)

    def read(self, i):
        check((type(i) is int or isinstance(i, np.integer)) and 0 <= i < len(self),
              'record outside admitted prefix')
        i = int(i)
        start, end = self.ends[i:i+2]
        n = end - start
        check(n > 0 and n * (continuous.RGB + continuous.PCM) <= 512 << 20,
              'recording exceeds staging budget')
        with continuous.ordinary(self.rgb) as rgb, continuous.ordinary(self.pcm) as pcm:
            base = self._base
            check(base._identity(rgb, pcm) == base._media, 'media changed')
            pixels = _read(rgb, start, n, continuous.RGB)
            audio = _read(pcm, start, n, continuous.PCM)
            check(base._identity(rgb, pcm) == base._media, 'media changed')
        image = np.frombuffer(pixels, np.uint8).reshape(n, 32, 32, 3)
        sound = np.frombuffer(audio, '<i2').reshape(n, 1000).astype(np.int16, copy=False)
        text = np.zeros(TEXT, dtype=np.int64)
        raw = np.frombuffer(self.captions[i][:TEXT], np.uint8)
        text[:raw.size] = raw
        text[:raw.size] += 1
        return image, sound, text


def _rgb(x):
    # Input ends in H,W,C. Keep the batch and optional time axis intact.
    out = np.moveaxis(x, -1, -3).astype(np.float32, order='C')
    out /= np.float32(127.5)
    out -= np.float32(1)
    return out


def _pcm(x):
    out = x.astype(np.float32, order='C')
    out /= np.float32(32768)
    return out


def windows(record, starts, horizons):
    """Use frames start..start+15 and predict the packet h ticks after that."""
    rgb, pcm, text = record
    n = len(rgb)
    check(rgb.dtype == np.uint8 and rgb.shape == (n, 32, 32, 3)
          and pcm.dtype == np.int16 and pcm.shape == (n, 1000)
          and text.dtype == np.int64 and text.shape == (TEXT,), 'invalid recording')
    starts, horizons = np.asarray(starts), np.asarray(horizons)
    check(starts.ndim == 1 and 0 < starts.size <= 1024 and horizons.shape == starts.shape
          and np.issubdtype(starts.dtype, np.integer) and np.issubdtype(horizons.dtype, np.integer)
          and np.all((0 <= starts) & (starts < n))
          and np.isin(horizons, HORIZONS).all(), 'invalid window')
    past = starts.astype(np.int64)[:, None] + np.arange(PAST, dtype=np.int64)
    h = horizons.astype(np.int64)
    future = past[:, -1] + h
    check(np.all(future < n), 'window crosses a recording boundary')
    return (_rgb(rgb[past]), _pcm(pcm[past]), np.repeat(text[None], h.size, axis=0), h,
            _rgb(rgb[future]), _pcm(pcm[future]))
