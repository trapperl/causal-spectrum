"""Matched failures for learning warnings without seeing device roles."""
import numpy as np

import revisit_world


TRAIN = ('stable', 'swap', 'lag', 'parity')
TEST = TRAIN + ('silent', 'opposite', 'stuck', 'shared_feedback', 'all_shared')


def make(seed, worlds=128, steps=1024, condition='swap'):
    """Vary only the formerly reliable device after a swap.

    The original swap makes this device a noisy copy of the primary signal.
    Replace that signal while preserving the device's exact flip sequence.
    A stuck device instead returns a single fixed bit without read noise.
    """
    if condition in revisit_world.CONDITIONS:
        return revisit_world.make(seed, worlds, steps, condition)
    if condition not in TEST:
        raise ValueError('Unknown warning condition')

    data = revisit_world.make(seed, worlds, steps, 'swap')
    p, reports = data['primary'], data['reports']
    after = np.arange(steps) >= data['switch'][:, None]
    changed = after[:, :, None] & (data['roles'] == 1)
    if condition == 'stuck':
        rng = np.random.default_rng([89021, seed])
        fixed = rng.integers(2, size=(worlds, 1, 1), dtype=np.int8)
        np.copyto(reports, fixed, where=changed)
    else:
        # XOR cancels the original primary bit, preserving the device noise.
        # Every switch occurs at t >= 1, so no previous bit is needed at t=0.
        if condition == 'lag':
            delta = p[:, 1:] ^ p[:, :-1]
        elif condition == 'parity':
            delta = p[:, :-1]
        else:  # opposite
            delta = np.ones_like(p[:, 1:])
        view = reports[:, 1:, :]
        np.bitwise_xor(view, delta[:, :, None], out=view, where=changed[:, 1:, :])
    return data
