"""Synthetic board contacts for the external chess observation rig.

A move makes a light lift and a stronger landing. These are two point-source
approximations even for a capture or a castle. Neither piece type nor legal
move data enters the impulse. Only acoustic propagation depends on location.
All distances are millimetres. Array order is [move, microphone, sample].
"""
from functools import lru_cache
from math import isqrt

import numpy as np


RATE, HALF, SAMPLES = 24000, 2048, 4096
PITCH = 55  # square spacing, measured from the centre of a1
MICS = ((-22, -20, 92), (407, -20, 92), (187, 416, 92))
SHIFTED = ((24, -42, 112), (379, 27, 105), (134, 400, 79))
LENGTH = 768


@lru_cache(maxsize=1)
def _wood():
    """Transient with three damped resonant modes, varied for every strike."""
    rng = np.random.default_rng(29481377)
    size = 256
    out = np.zeros((size, LENGTH), dtype=np.int32)
    out[:, :30] = (rng.integers(-128, 129, (size, 30), dtype=np.int32)
                   * np.arange(30, 0, -1, dtype=np.int32))
    for lo, hi, strength in [(540, 1500, 3100), (2300, 6200, 2400), (9800, 25000, 1800)]:
        # y[n] = (2*r*cos(w))*y[n-1] - r*r*y[n-2], with Q15 coefficients.
        # Vary frequency via the difference from 2*r and vary damping.
        r = rng.integers(32310, 32620, size)
        gain = 2*r - rng.integers(lo, hi, size)
        decay = (r*r) >> 15
        prev = rng.integers(-strength, strength+1, size)
        now = prev + (rng.integers(-strength, strength+1, size) * isqrt(lo) // 181)
        for i in range(LENGTH):
            out[:, i] += now
            v = gain*now - decay*prev
            prev, now = now, np.sign(v)*(np.abs(v) >> 15)
    out[:, -64:] = out[:, -64:] * np.arange(63, -1, -1, dtype=np.int32) // 64
    out = out*4096 // np.max(np.abs(out), axis=1, keepdims=True)
    out.flags.writeable = False
    return out


def _distances(x, y, mics):
    dx, dy, z = x[:, None]-mics[:, 0], y[:, None]-mics[:, 1], mics[:, 2]
    d2 = dx*dx + dy*dy + z*z
    return np.fromiter(map(isqrt, d2.flat), dtype=np.int32, count=d2.size).reshape(d2.shape)


def _strike(mix, sq, random, microphones, offset, level):
    # Mechanical variation is independent of move, location and piece class.
    wave = _wood()[random[:, 0] & 255]
    x = (sq & 7)*PITCH + random[:, 1] % 35 - 17
    y = (sq >> 3)*PITCH + random[:, 2] % 35 - 17
    d = _distances(x, y, microphones)
    # Allow uncertainty in the effective emitting edge of the contact.
    travel = d + random[:, 3:6] % 39 - 19
    onset = (offset + 108 + random[:, 6:7] % 280) + (travel*24 + 171)//343
    strength = level*(128 + random[:, 7:8] % 129)//256
    mic_gain = 216 + random[:, 8:11] % 81
    amplitude = strength*mic_gain//256 * 570 // (300+d)
    rows = np.arange(len(sq))[:, None, None]
    channels = np.arange(3)[None, :, None]
    idx = np.arange(LENGTH, dtype=np.int32)
    def mix_path(delay, gain):
        at = delay[:, :, None] + idx
        mix[rows, channels, at] += (wave[:, None, :] * gain[:, :, None]) >> 12
    mix_path(onset, amplitude)
    # Reflections from two walls, using mirror sources. Different material
    # absorption on each action. Times include the full reflected path.
    wall1 = _distances(x, -900-y, microphones)
    wall2 = _distances(2040-x, y, microphones)
    for distance, weight in [(wall1, random[:, 11:12] % 36 + 27),
                             (wall2, random[:, 12:13] % 24 + 14)]:
        mix_path(onset + ((distance-travel)*24 + 171)//343, amplitude*weight//256)


def render(moves, seed, *, quiet=False, decoy=False, shifted=False):
    """Return N × 3 × 4096 signed little-endian PCM samples, no metadata.

    Keep the seed and move order fixed for comparisons. Quiet removes the
    lift, decoy adds one independent knock in a random half and shifted moves
    all microphones. Noise and the original sources stay paired.
    """
    moves = np.asarray(moves)
    if moves.ndim != 1 or (moves.size and moves.dtype.kind not in 'iu'):
        raise ValueError('expected packed move integers')
    moves = moves.astype(np.int32)
    out = np.empty((len(moves), 3, SAMPLES), dtype='<i2')
    mics = np.asarray(SHIFTED if shifted else MICS, dtype=np.int32)
    contacts = np.random.default_rng([seed, 1])
    noise = np.random.default_rng([seed, 2])
    for start in range(0, len(moves), 128):
        m = moves[start:start+128]
        r = contacts.integers(0, 1 << 30, (len(m), 3, 16), dtype=np.int32)
        buf = noise.integers(-250, 251, (len(m), 3, SAMPLES), dtype=np.int32)
        if not quiet:
            _strike(buf, m & 63, r[:, 0], mics, 0, 3700)
        _strike(buf, (m >> 6) & 63, r[:, 1], mics, HALF, 10600)
        if decoy:
            half = (r[:, 2, 14:15] & 1) * HALF
            _strike(buf, r[:, 2, 13] & 63, r[:, 2], mics, half, 10200)
        out[start:start+len(m)] = np.clip(buf, -32768, 32767)
    return out
