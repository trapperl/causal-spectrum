"""Integer shared wiring memory for two physical command alphabets.

The supplied pairing is reverse signs on the motor and toggle the low
button bit on the panel. No actual wiring tape is a learning input.
"""
from collections import Counter
from itertools import combinations

import numpy as np

from effect_rows import EffectTable

DEPTH = 8
SIZE = 3**DEPTH
Q = 4096
UNKNOWN = 2
BITS = np.array([i.bit_count() for i in range(16)], dtype=np.int64)


def clean_panel(contexts, after):
    """Discover the smallest consistent bit blocks for each toggle.

    The candidate family includes each of the eight input bits and all
    pairs. No switch or output dependency is specified. Reject a problem
    if the observed toggles cannot be explained in this family.
    """
    if contexts.shape != (4, 128) or after.shape != contexts.shape:
        raise ValueError('expected 128 measured transitions per button')
    if contexts.dtype.kind not in 'iu' or after.dtype.kind not in 'iu':
        raise ValueError('expected integer panel data')
    ids = np.arange(256)
    answers = np.tile((ids & 15)[:, None], (1, 4))
    blocks = []
    for button, (x, y) in enumerate(zip(contexts, after)):
        for bit in range(4):
            effect = ((x ^ y) >> bit) & 1
            for size in (0, 1, 2):
                for block in combinations(range(8), size):
                    mask = sum(1 << j for j in block)
                    allowed = np.zeros(256, dtype=np.int64)
                    np.bitwise_or.at(allowed, x & mask, 1 << effect)
                    law = allowed[ids & mask]
                    if np.all((law == 1) | (law == 2)):
                        break
                else:
                    continue
                break
            else:
                raise ValueError('no complete consistent observed block')
            answers[:, button] ^= (law - 1) << bit
            blocks.append(block)
    return answers.reshape(16, 16, 4), blocks


def evidence(error, alternative):
    """Classify the observed effect. An equal cost withholds the label."""
    return np.where(error == alternative, UNKNOWN, alternative < error).astype(np.int64)


def rig_evidence(before, commanded, after, t, policy):
    def loss(c):
        return ((policy.forecast(before, c, t)[:, 2:] - after[:, 2:])**2).sum(axis=1)
    return evidence(loss(commanded), loss(-commanded))


def panel_evidence(before, commanded, after, switches, panel):
    def loss(c):
        return BITS[panel[switches, before, c] ^ after]
    return evidence(loss(commanded), loss(commanded ^ 1))


def _fit(sequences):
    """Compare empirical one-step and ordered two-step observation laws."""
    book = EffectTable((1, 2))
    keys = set()
    for stream in sequences:
        if stream.ndim != 1 or stream.dtype.kind not in 'iu' or np.any((stream < 0) | (stream > 2)):
            raise ValueError('expected integer symbols 0, 1, or 2')
        values = stream.tolist()
        state = SIZE - 1
        for i, y in enumerate(values):
            if y != UNKNOWN:
                for depth in range(DEPTH+1):
                    h = (depth, state % 3**depth)
                    keys.add(h)
                    book.add(h, 1, y)
                    if i+1 < len(values) and values[i+1] != UNKNOWN:
                        book.add(h, 2, (y, values[i+1]))
            state = (state*3 + y) % SIZE
    return book.freeze(), sorted(keys)


class Memory:
    def __init__(self, streams):
        self.table, self.keys = _fit(streams)

    def rates(self, pool=True, limit=DEPTH):
        """All 6561 suffixes. Keep the sample totals and level for sharing.

        Empirical row equality is exact. Using the combined support as a
        confidence weight on another episode is a separate hypothesis.
        """
        states = np.arange(SIZE)
        p = np.zeros(SIZE, dtype=np.int64)
        for depth in range(limit + 1):
            totals = Counter()
            level = {}
            for h in self.keys:
                if h[0] != depth:
                    continue
                group = self.table.label(h) if pool else None
                # Incomplete evidence can be used locally, never for transfer.
                if group is None:
                    group = h
                level[h] = group
                totals[group] += self.table.support(h, 1)
            scale = 3**depth
            counts = np.zeros((scale, 2), dtype=np.int64)
            for h, group in level.items():
                row = dict(self.table.row(h, 1))
                n = totals[group]
                b, remainder = divmod(n*row.get(1, 0), sum(row.values()))
                if remainder:
                    raise ArithmeticError('nonintegral empirical rate')
                counts[h[1]] = n, b
            n, b = counts[states % scale].T
            p = (b*Q + 2*p + (n+2)//2) // (n+2)
        return p


def next_states(state, symbol):
    return (state*3 + symbol) % SIZE


def rig_command(wanted, p):
    return np.where(2*p > Q, -wanted, wanted)


def panel_command(panel, before, switches, target, remaining, p):
    first = panel[switches, before]
    if remaining == 2:
        pairs = panel[switches[..., None], first]
        loss = BITS[pairs ^ target[..., None, None]].min(axis=-1)
    else:
        loss = BITS[first ^ target[..., None]]
    expected = loss*(Q-p[..., None]) + loss[..., np.arange(4) ^ 1]*p[..., None]
    return expected.argmin(axis=-1)
