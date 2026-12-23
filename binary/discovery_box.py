"""Hidden generators for the discovery experiment. Simulator and scoring only.

Reset to state zero, apply one transition for each action, then emit the
state's output bit. The extra bit is zero at reset in every family. No
training record includes the transition table, action roles or description.
"""
from numbers import Integral

import numpy as np


FAMILIES = ('case_a', 'case_b', 'case_c', 'challenge')


def _settings(family, seed, index):
    if family not in FAMILIES:
        raise ValueError('Unknown mechanism family')
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0
           for x in (seed, index)):
        raise ValueError('Expected nonnegative integer seed and case index')
    rng = np.random.default_rng([88511, int(seed), int(index), FAMILIES.index(family)])
    return rng.permutation(3).tolist(), int(rng.integers(2))


def box(family, seed, index):
    """Build a fresh deterministic three-action machine for one simulated rig."""
    (a, b, c), variant = _settings(family, seed, index)
    if family == 'case_a':
        # A latch. One control toggles, one writes a fixed value, one waits.
        rows = [(1-s, variant, s) for s in range(2)]
        out = [0, 1]
        text = (f'Action {a} toggles the bit. Action {b} sets it to {variant}. '
                f'Action {c} leaves it unchanged.')
    elif family == 'case_b':
        # Bounded charge with reversible accumulation, initially empty.
        limit = 2 + variant
        rows = [(min(level+1, limit), max(level-1, 0), level)
                for level in range(limit+1)]
        out = [0]*limit + [1]
        text = (f'A counter starts at zero and stays between zero and {limit}. '
                f'Action {a} raises it by one, {b} lowers it by one and {c} waits. '
                f'The bit is on only at {limit}.')
    elif family == 'case_c':
        # High bit stores the response. Low bit records whether a pulse is armed.
        rows = []
        out = []
        for state in range(4):
            value, armed = divmod(state, 2)
            rows.append((2*value+1, 2*(value ^ armed), state if variant else 2*value))
            out.append(value)
        effect = 'leaves both unchanged' if variant else 'disarms without toggling'
        text = (f'Action {a} arms a switch. Action {b} toggles the bit if armed '
                f'and then disarms. Action {c} {effect}.')
    else:
        # Delay line. The only visible bit is the oldest of the three.
        rows = []
        out = []
        for state in range(8):
            head = state >> 2
            shift = (state << 1) & 7
            rows.append((shift, shift+1, shift+head if variant else state))
            out.append(head)
        effect = 'moves the oldest bit to the end' if variant else 'waits'
        text = (f'A queue starts with three zeros. Actions {a} and {b} remove '
                f'the oldest bit and append zero and one respectively. Action {c} '
                f'{effect}. The response is the oldest bit.')
    # Convert role order into anonymous action order.
    table = [[0, 0, 0] for _ in rows]
    for row, destinations in zip(table, rows):
        row[a], row[b], row[c] = destinations
    return {'next': table, 'out': out, 'description': text}
