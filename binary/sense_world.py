"""A switchyard with three simulated senses. Inputs can be anonymous event codes or permuted raw samples."""
from itertools import product

import numpy as np

SEEDS = (11, 22, 33, 44, 55)
# Number of matched groups, total frames, minimum and maximum pulses per stream.
SPLITS = {
    'train': (96, 10, 2, 4),
    'fresh': (64, 10, 2, 4),
    'long': (128, 40, 5, 9),
    'challenge': (64, 96, 12, 20),
}
_FACTORS = np.array(list(product((0, 1), repeat=3)), dtype=np.uint8)
# Sixteen samples of two or four square-wave cycles at a common sampling rate.
_TONES = np.array([([1]*4 + [-1]*4)*2, ([1]*2 + [-1]*2)*4], dtype=np.int16)


def channels(seed):
    """Evaluator's wiring. The first channel of each type is relevant."""
    p = np.random.default_rng([87801, seed]).permutation(9).reshape(3, 3)
    return dict(zip(('vision', 'audio', 'touch'), p.tolist()))


def targets(factors):
    """Two future binary outcomes given visual lane, last tone and tap parity."""
    x = np.asarray(factors)
    if x.ndim != 2 or x.shape[1] != 3 or not ((x == 0) | (x == 1)).all():
        raise ValueError('Expected three binary factors per episode')
    lane, tone, parity = x.astype(np.uint8).T
    return np.column_stack([np.where(lane == 0, tone, parity), lane ^ tone ^ parity])


def read(sense, raw):
    """Fixed sensor adapter. Return 0 for silence, 1 or 2 for the two events."""
    if sense == 'vision':
        # A two-row strip with a left and right half.
        score = raw.sum(axis=-2).reshape(*raw.shape[:-2], 2, 2).sum(axis=-1)
        floor = 12
    elif sense == 'audio':
        score = np.abs(raw @ _TONES.T)
        floor = 32
    elif sense == 'touch':
        score = raw
        floor = 3
    else:
        raise ValueError(sense)
    detected = (score.max(-1) > floor) & (score[..., 0] != score[..., 1])
    return np.where(detected, score.argmax(-1) + 1, 0).astype(np.uint8)


def _render(sense, codes, rng):
    """Render a light, sound or contact. Amplitudes and jitter match within groups."""
    shape = (len(codes), 1, *codes.shape[2:])
    amplitude = rng.integers(6, 11, shape, dtype=np.int16)
    side = (codes[..., None] == np.array([1, 2])) * amplitude[..., None]
    if sense == 'audio':
        sign = rng.choice(np.array([-1, 1], np.int16), size=(*shape, 1))
        noise = rng.integers(-1, 2, (*shape, 16), dtype=np.int16)
        return (side @ _TONES) * sign + noise
    if sense == 'vision':
        light = np.repeat(side, 2, axis=-1)[..., None, :]
        return light + rng.integers(0, 2, (*shape, 2, 4), dtype=np.int16)
    return side + rng.integers(0, 2, (*shape, 2), dtype=np.int16)


def _plans(rng, sense, groups, frames, low, high):
    # Each of eight variants has identical timing, distractors and nuisance draws.
    codes = np.zeros((groups, 8, frames, 3), dtype=np.uint8)
    col = ('vision', 'audio', 'touch').index(sense)
    for stream in range(3):
        # Both distractors have exactly balanced final factors across groups.
        latent = (np.broadcast_to(_FACTORS[None, :, col], (groups, 8)) if stream == 0
                  else (rng.permutation(groups) % 2).astype(np.uint8)[:, None])
        if sense == 'vision':
            codes[:, :, -1, stream] = 1 + latent
            continue
        for g in range(groups):
            n = int(rng.integers(low, high + 1))
            # At least one fully quiet frame between history and the final light.
            times = np.sort(rng.choice(frames - 2, n, replace=False))
            bits = rng.integers(0, 2, n, dtype=np.uint8)
            if sense == 'audio':
                chosen = n - 1
            else:
                chosen = int(rng.integers(n))
            bits[chosen] = 0
            codes[g, :, :, stream][:, times] = bits + 1
            adjustment = np.bitwise_xor.reduce(bits) if sense == 'touch' else 0
            codes[g, :, times[chosen], stream] = 1 + (latent[g] ^ adjustment)
    return codes


_SAMPLES = {'vision': 8, 'audio': 16, 'touch': 2}


def _permutation(seed):
    # Independent of the channel shuffle, split and episode generator.
    return np.random.default_rng([87803, seed]).permutation(3 * sum(_SAMPLES.values()))


def raw_layout(seed):
    """Evaluator only. Return the original channel ID of every raw sample."""
    ids = [j for sense, js in channels(seed).items() for j in js for _ in range(_SAMPLES[sense])]
    return np.asarray(ids)[_permutation(seed)].tolist()


def _generate(seed, split, raw):
    groups, frames, low, high = SPLITS[split]
    rng = np.random.default_rng([87802, seed, tuple(SPLITS).index(split)])
    width = 3 * sum(_SAMPLES.values()) if raw else 9
    observed = np.zeros((groups, 8, frames, width), dtype=np.int8 if raw else np.uint8)
    offset = 0
    for sense, ids in channels(seed).items():
        plan = _plans(rng, sense, groups, frames, low, high)
        signals = _render(sense, plan, rng)
        if raw:
            n = len(ids) * _SAMPLES[sense]
            observed[..., offset:offset+n] = signals.reshape(groups, 8, frames, n)
            offset += n
        else:
            observed[..., ids] = read(sense, signals)
    rows = rng.permutation(groups*8)
    data = observed.reshape(-1, frames, width)[rows]
    if raw:
        data = np.take(data, _permutation(seed), axis=-1)
    return data, _FACTORS[rows % 8], rows // 8


def make(seed, split):
    """Return shuffled episodes [row, frame, channel], factors and matched group IDs.

    The factors and IDs are for scoring, matching and deriving training outcomes.
    Rendering and the sensor adapter are fixed. All amplitudes are well separated.
    """
    return _generate(seed, split, raw=False)


def make_raw(seed, split):
    """Same draws before the fixed adapters. Return 78 shuffled signed samples per frame."""
    return _generate(seed, split, raw=True)
