"""Sparse, integer-only audiovisual localization on a learned Hangar route.

One checkpoint reads a pre-action camera image and completed stereo interval.
Position is estimated among successful landmarks. Loss risk is a separate
same-time comparison with both successful and failed practice histories.
"""

from math import isqrt

import numpy as np

from .engine import PCM_SHAPE, RGB_SHAPE


SIZE = 40
HISTORY = 3


def sample(obs):
    """32 patch brightnesses, three color means and five stereo cues."""
    frame, pcm = obs
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.shape != RGB_SHAPE or not isinstance(pcm, np.ndarray)
            or pcm.shape != PCM_SHAPE or pcm.dtype != np.int16):
        raise ValueError("Expected an RGB frame and four tics of stereo PCM")
    # Restrict sampling to the upper scene. Each 40x40 patch has 100 samples.
    rgb = frame[2:160:4, 2::4].astype(np.int32)
    r, g, b = rgb.transpose(2, 0, 1)
    patches = (r + 2*g + b).reshape(4, 10, 8, 10)
    light = patches.sum(axis=(1, 3), dtype=np.int32) // 400
    color = rgb.sum(axis=(0, 1), dtype=np.int32) // 3200

    # Widen first, including -32768. The largest stereo difference sum
    # is 2520*65535. Scaling the ratios below uses Python integers.
    wave = pcm.astype(np.int32)
    levels = np.abs(wave).reshape(2, 1260, 2).sum(axis=1, dtype=np.int32)
    (a, b), (c, d) = levels.tolist()
    left, right = a+c, b+d
    scale = left+right+2520*64
    width = int(np.abs(wave[:, 0]-wave[:, 1]).sum(dtype=np.int32))
    audio = (10*(left//2520).bit_length(), 10*(right//2520).bit_length(),
             128+64*(right-left)//scale, 128+64*(c+d-a-b)//scale, 96*width//scale)
    return tuple(light.ravel().tolist()) + tuple(color.tolist()) + audio


def context(trail):
    """Recent samples, newest first. Pad short histories with the first view."""
    if not trail:
        raise ValueError("Empty route history")
    return tuple(v for i in range(HISTORY) for v in trail[max(0, len(trail)-1-i)])


def distance(a, b):
    """Mean audiovisual difference with recency weights 4, 2 and 1."""
    if len(a) != HISTORY*SIZE or len(b) != HISTORY*SIZE:
        raise ValueError("Expected two checkpoint histories")
    total = 0
    for i, weight in enumerate((4, 2, 1)):
        lo, hi = i*SIZE, (i+1)*SIZE
        total += weight*sum(abs(x-y) for x, y in zip(a[lo:hi], b[lo:hi]))
    return (total + 7*SIZE//2) // (7*SIZE)


class RouteMap:
    """Frozen training examples and median landmarks indexed by route progress."""

    def __init__(self, rows):
        if not rows or not any(won for _, won in rows):
            raise ValueError("Need a successful practice trail")
        self._rows = rows
        count = max(len(raw)//SIZE for raw, won in rows if won)
        if not count:
            raise ValueError("Empty winning trail")
        lengths = np.array([len(raw)//SIZE for raw, _ in rows], dtype=np.int32)
        wins = np.array([won for _, won in rows], dtype=np.bool_)
        table = np.zeros((len(rows), count, SIZE), dtype=np.int16)
        for i, (raw, won) in enumerate(rows):
            if type(won) is not bool or not raw or len(raw) % SIZE:
                raise ValueError("Invalid practice trail")
            data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, SIZE)
            table[i, :len(data)] = data[:count]

        # Use the lower median to avoid fractional values. Do not pad a
        # short loss with invented observations after the game ended.
        self._bank, landmarks = [], []
        for place in range(count):
            live = lengths > place
            positives = table[wins & live, place]
            k = (len(positives)-1)//2
            landmarks.append(np.partition(positives, k, axis=0)[k])
            indices = [max(0, place-i) for i in range(HISTORY)]
            self._bank.append((table[np.flatnonzero(live)[:, None], indices], ~wins[live]))
        self._reference = np.stack(landmarks)

    @classmethod
    def fit(cls, episodes):
        rows = []
        for trail, won in episodes:
            if any(len(view) != SIZE for view in trail):
                raise ValueError("Invalid checkpoint size")
            rows.append((b"".join(bytes(view) for view in trail), won))
        return cls(rows)

    def to_dict(self):
        return dict(rows=[[raw.hex(), won] for raw, won in self._rows])

    @classmethod
    def from_dict(cls, data):
        return cls([(bytes.fromhex(raw), won) for raw, won in data["rows"]])

    def _risk(self, expected, query):
        bank, failed = self._bank[min(expected, len(self._bank)-1)]
        # Differences fit int16. The weighted sum is <= 7*40*255 = 71,400.
        d = np.abs(bank-query).sum(axis=2, dtype=np.int32)
        scores = 4*d[:, 0] + 2*d[:, 1] + d[:, 2]
        k = min(isqrt(len(scores)), 17)
        cutoff = np.partition(scores, k-1)[k-1]
        near = scores <= cutoff  # Include all ties regardless of storage order.
        return 100*int(np.count_nonzero(near & failed)) // int(np.count_nonzero(near))

    def assess(self, trail):
        """Estimate a place from the available views, independently of the clock."""
        expected = len(trail)-1
        query = np.asarray(context(trail), dtype=np.int16).reshape(HISTORY, SIZE)
        # Minimum-cost paths through at most three observations. Each can
        # advance one step, hold, skip one step or restart at a new landmark.
        # Never fill a missing history with independent matching evidence.
        delta = np.abs(query[:min(HISTORY, len(trail)), None, :] - self._reference)
        costs = delta.sum(axis=2, dtype=np.int32)
        score = costs[-1]
        for i in range(len(costs)-2, -1, -1):
            # Identical views provide no evidence for advancing over holding.
            hold = 0 if np.array_equal(query[i], query[i+1]) else 5*SIZE
            prior = np.minimum(score + hold, score.min() + 15*SIZE)
            prior[1:] = np.minimum(prior[1:], score[:-1])
            prior[2:] = np.minimum(prior[2:], score[:-2]+7*SIZE)
            score = costs[i] + prior
        # The maximum path cost is 3*40*(255+15) < 2**15. For tied
        # landmarks report the closest in time while preserving zero margin.
        matches = np.flatnonzero(score == score.min())
        place = int(matches[np.abs(matches-expected).argmin()])
        margin = int(np.partition(score, 1)[1]-score[place])//SIZE if len(score) > 1 else 0
        error = int(delta[0, place, :32].sum()) // 32
        return dict(place=place, risk=self._risk(expected, query), error=error,
                    margin=margin, uncertain=margin < 3 or error > 18, lag=expected-place)
