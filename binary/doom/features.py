"""Causal integer features for four-tic decisions. Use one Encoder per episode.

Indices in push()'s 64 trits
  0:20   brightness relative to the view
 20:30   absolute change from the previous sampled image
 30:40   warm/cool contrast (grid) or adjacent-byte contrast (flat)
 40:45   PCM present, left level, right level, louder channel, level change
 45:52   four tic levels, late vs early level, stereo width, high-frequency activity
 52:58   travel, turn, strafe, attack, use/weapon change, button hold duration
 58:64   recent stereo side and age, turns, stalled advances, shots and use

The fixed samplers and thresholds are supplied priors. The flat control samples
the same number of locations in byte order without rows, RGB triplets or labels.
A missing PCM packet breaks the onset comparison. It is not a zero waveform.
"""
from collections import deque

import numpy as np


def _bins(values, low, high):
    """Three integer bands, with the two thresholds in their upper bands."""
    return ((values >= low).astype(np.uint8) + (values >= high)).tolist()


def _level(value):
    return int(value >= 48) + int(value >= 512)


def _contrast(a, b):
    """Return 0 for stronger first input, 1 for a tie and 2 for stronger second."""
    if a > b + max(32, b // 4):
        return 0
    if b > a + max(32, a // 4):
        return 2
    return 1


def _flat_offsets(size):
    # One byte from each interval. Dither the offset to avoid periodic aliasing.
    i = np.arange(20 * 192, dtype=np.int64)
    return (i * size + (1543 * i) % size) // len(i)


_OFFSETS = _flat_offsets(230400)


def _visual_samples(frame, mode):
    if mode == 'flat':
        data = frame.ravel()
        samples = data[_OFFSETS].astype(np.int32)
        detail = np.abs(samples - data[_OFFSETS + 1])
        return samples.reshape(20, -1), detail.reshape(20, -1)
    # Sample 4 x 5 patches. The bottom 48 rows never enter the grid.
    # Widen before all additions, shifts and subtractions.
    rgb = frame[2:192:4, 2::4].astype(np.int32).reshape(4, 12, 5, 16, 3)
    r, g, b = rgb.transpose(4, 0, 2, 1, 3).reshape(3, 20, -1)
    return (r + 2*g + b) >> 2, r - ((g + b) >> 1)


def _direction(buttons, first, second):
    return (int(first in buttons) - int(second in buttons)) % 3


class Encoder:
    """Read only the current RGB packet, completed audio interval and past keys."""

    def __init__(self, vision='grid', audio=True, slow=True):
        if vision not in ('grid', 'flat', 'none'):
            raise ValueError('Unknown vision mode')
        self.vision = vision
        self.audio = audio
        self.slow = slow
        self.signature = ()
        self.cue = ''
        self._image = self._volume = self._buttons = None
        self._held = 0
        self._history = deque(maxlen=8)

    def _sight(self, frame):
        if self.vision == 'none':
            return [0] * 40
        pixels, detail = _visual_samples(frame, self.vision)
        # All image reductions sum at most 3,840 values of magnitude <= 255.
        means = pixels.sum(axis=1, dtype=np.int32) // pixels.shape[1]
        # Only the top two patch rows, or the first 40% of flat bytes.
        # Neither inventory and weapon changes nor action history identify a place.
        top = means[:10] if self.vision == 'grid' else means[:8]
        self.signature = tuple(_bins(top, 48, 96))
        middle = int(means.sum()) // 20
        visual = _bins(means - ((middle + 72) // 2), -15, 16)
        # Pair vertically aligned patches on the grid. For a byte stream,
        # pair consecutive regions without any information about rows.
        paired = (2, 2, 5, -1) if self.vision == 'grid' else (10, 2, 1, -1)
        if self._image is None:
            visual.extend([0] * 10)
        else:
            delta = np.abs(pixels - self._image).reshape(paired)
            motion = delta.sum(axis=(1, 3), dtype=np.int32) // (2 * pixels.shape[1])
            visual.extend(_bins(motion.ravel(), 4, 20))
        self._image = pixels
        patch = detail.reshape(paired)
        color = patch.sum(axis=(1, 3), dtype=np.int32) // (2 * pixels.shape[1])
        bounds = (-6, 7) if self.vision == 'grid' else (5, 18)
        return visual + _bins(color.ravel(), *bounds)

    def _sound(self, pcm):
        self.cue = ''
        if not self.audio or pcm is None:
            self._volume = None
            return [0] * 12
        # abs(-32768) and adjacent differences require widening before computing.
        # Even 5,040 differences of 65,535 sum to less than 2**29.
        wave = pcm.astype(np.int32)
        amplitude = np.abs(wave)
        levels = amplitude.reshape(4, 630, 2).sum(axis=1, dtype=np.int32) // 630
        left, right = (levels.sum(axis=0) // 4).tolist()
        volume = max(left, right)
        side = _contrast(left, right) if volume >= 48 else 1
        change = _contrast(self._volume, volume) if self._volume is not None else 1
        self._volume = volume
        if volume >= 48:
            self.cue = ('Sound is stronger on the left.', 'Both channels have similar levels.',
                        'Sound is stronger on the right.')[side]
        ticks = levels.max(axis=1).tolist()
        late = _contrast((ticks[0] + ticks[1]) // 2, (ticks[2] + ticks[3]) // 2)
        total = int(amplitude.sum(dtype=np.int32))
        width = int(np.abs(wave[:, 0] - wave[:, 1]).sum(dtype=np.int32))
        edges = int(np.abs(wave[1:] - wave[:-1]).sum(dtype=np.int32))
        return [1, _level(left), _level(right), side, change,
                *map(_level, ticks), late,
                int(8*width > total) + int(2*width > total),
                int(4*edges > total) + int(edges > total)]

    def push(self, frame, pcm, previous):
        """Consume one decision boundary, returning exactly 64 Python integers."""
        if self.vision != 'none' and (not isinstance(frame, np.ndarray)
                or frame.shape != (240, 320, 3) or frame.dtype != np.uint8):
            raise ValueError('Expected 240 x 320 RGB uint8')
        if self.audio and pcm is not None and (not isinstance(pcm, np.ndarray)
                or pcm.shape != (2520, 2) or pcm.dtype != np.int16):
            raise ValueError('Expected 2520 x 2 stereo int16 or None')
        buttons = frozenset(previous)
        motion_observed = self._image is not None
        sight, sound = self._sight(frame), self._sound(pcm)
        self._held = min(self._held + 1, 8) if buttons == self._buttons else 1
        self._buttons = buttons
        travel = _direction(buttons, 'MOVE_FORWARD', 'MOVE_BACKWARD')
        turn = _direction(buttons, 'TURN_LEFT', 'TURN_RIGHT')
        strafe = _direction(buttons, 'MOVE_LEFT', 'MOVE_RIGHT')
        attack = 1 if 'ATTACK' in buttons else 2 * int('ALTATTACK' in buttons)
        use = 1 if 'USE' in buttons else 2 * int(any('WEAPON' in b for b in buttons))
        keys = [travel, turn, strafe, attack, use, int(self._held >= 2) + int(self._held >= 8)]
        memory = [0] * 6
        if self.slow:
            side = sound[3] if sound[0] and sound[3] != 1 else None
            stalled = motion_observed and travel == 1 and sum(sight[20:30]) <= 2
            self._history.append((side, (0, -1, 1)[turn], stalled, attack != 0, use == 1))
            if self.audio:
                memory[:2] = [1, 2]
                for age, row in enumerate(reversed(self._history)):
                    if row[0] is not None:
                        memory[:2] = [row[0], int(age >= 2)]
                        break
            turns = sum(row[1] for row in self._history)
            memory[2] = 1 + int(turns > 0) - int(turns < 0)
            for j in range(2, 5):
                memory[j + 1] = min(2, sum(row[j] for row in self._history))
        return tuple(sight + sound + keys + memory)
