"""Paired streams for testing memory repair, with one hidden tap error."""
import numpy as np

from sense_world import SPLITS, channels, make

STEPS = 64


def wiring(seed):
    """Evaluator only. Each sensor is (mask over V=4, A=2, T=1, invert).

    A zero mask denotes an independent random distractor.
    """
    rng = np.random.default_rng([87901, seed])
    masks = rng.permutation([6, 5, 3, 0, 0]).tolist()
    return list(zip(masks, rng.integers(0, 2, len(masks)).tolist()))


def make_stream(seed, split, noise=10):
    """Continue each sensor history with taps and one additional reading per tick.

    Only the observed events (one of clean or damaged), sensor IDs and bits are
    inputs after initialization. Both branches see the same additional readings.
    The hidden truth is the post-tap state. The first reading that can reveal
    the faulty tap occurs at its own tick. Time indices start at zero.
    """
    if (isinstance(noise, bool) or not isinstance(noise, (int, np.integer))
            or not 0 <= noise <= 100):
        raise ValueError('Expected a whole percentage from 0 to 100')
    initial, factors, _ = make(seed, split)
    rng = np.random.default_rng([87902, seed, tuple(SPLITS).index(split)])
    n = len(initial)
    shape = (n, STEPS)
    pads = channels(seed)['touch']
    clean = np.zeros((*shape, initial.shape[-1]), dtype=np.uint8)
    clean[:, :, pads] = rng.integers(1, 3, (*shape, len(pads)), dtype=np.uint8)
    truth = np.repeat(factors[:, None, :], STEPS, axis=1)
    toggles = (clean[:, :, pads[0]] == 2).cumsum(axis=1)
    truth[:, :, 2] ^= (toggles % 2).astype(np.uint8)

    # A disagreement on its own reveals two candidates for the erroneous bit.
    table = np.asarray(wiring(seed), dtype=np.uint8)
    sensors = rng.integers(0, len(table), shape, dtype=np.uint8)
    mask, invert = np.moveaxis(table[sensors], -1, 0)
    v, a, t = np.moveaxis(truth, -1, 0)
    bits = rng.integers(0, 2, shape, dtype=np.uint8)
    for code, value in ((6, v ^ a), (5, v ^ t), (3, a ^ t)):
        bits[mask == code] = value[mask == code]
    # Every noise level uses the same draws, including for the error time.
    flips = rng.integers(100, size=shape) < noise
    bits ^= invert ^ ((mask != 0) & flips)

    # Change only what the model saw. The physical state and checks are fixed.
    when = rng.integers(4, 16, n)
    damaged = clean.copy()
    index = np.arange(n), when, pads[0]
    damaged[index] = 3 - clean[index]
    return dict(initial=initial, clean=clean, damaged=damaged, when=when,
                sensors=sensors, bits=bits, truth=truth)
