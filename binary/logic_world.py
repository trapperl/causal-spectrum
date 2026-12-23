"""Synthetic reversible dynamics. Only the simulator and evaluator know the rules."""
from functools import lru_cache

import numpy as np


SEEDS = (11, 22, 33, 44, 55)
WIDTH, ACTIONS, DISTRACTORS = 8, 4, 4

# One control function per block, indexed by (a,b) in order 00, 01, 10, 11.
_TABLES = np.array([
    [0, 0, 1, 1],  # a
    [1, 0, 1, 0],  # NOT b
    [0, 0, 0, 1],  # AND
    [0, 1, 1, 1],  # OR
    [0, 1, 1, 0],  # XOR
    [0, 0, 1, 0],  # a AND NOT b
    [1, 0, 1, 1],  # a OR NOT b
    [1, 1, 1, 0],  # NAND
], dtype=np.uint8)


def split(seed):
    """All 256 states, divided by parity before adding any nuisance observations."""
    ids = np.random.default_rng([87201, seed]).permutation(1 << WIDTH)
    x = ((ids[:, None] >> np.arange(WIDTH)) & 1).astype(np.uint8)
    train = np.bitwise_xor.reduce(x, axis=1) == seed % 2
    return x[train], x[~train]


@lru_cache(maxsize=32)
def _world(seed):
    rng = np.random.default_rng([87202, seed])
    functions = iter(rng.permutation(len(_TABLES)).tolist())
    actions = []
    for _ in range(ACTIONS):
        blocks = []
        for positions in rng.permutation(WIDTH).reshape(2, 4):
            blocks.append((tuple(positions.tolist()), next(functions), int(rng.integers(2))))
        actions.append((tuple(blocks), tuple(rng.permutation(WIDTH).tolist())))
    return tuple(actions)


def _action(seed, action):
    if not isinstance(action, (int, np.integer)) or not 0 <= action < ACTIONS:
        raise ValueError('Unknown action')
    return _world(seed)[action]


def step(seed, x, action):
    """Advance rows of eight causal bits. Both copies of each toggle cancel in parity."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.all((x == 0) | (x == 1)):
        raise ValueError('Expected a matrix with eight binary columns')
    x = x.astype(np.uint8, copy=False)
    blocks, shuffle = _action(seed, action)
    y = x.copy()
    for (a, b, c, d), gate, invert in blocks:
        # Recovering the controls first makes the same target toggle reversible.
        toggle = _TABLES[gate, (x[:, a] << 1) | x[:, b]]
        y[:, c] ^= toggle
        y[:, d] ^= toggle
        y[:, a] ^= invert
        y[:, b] ^= invert
    return y[:, shuffle]


def supports(seed, action):
    """Ground-truth dependencies per output column, for scoring only."""
    blocks, shuffle = _action(seed, action)
    inputs = [(j,) for j in range(WIDTH)]
    for (a, b, c, d), gate, _ in blocks:
        table = _TABLES[gate].reshape(2, 2)
        controls = []
        if np.any(table[0] != table[1]):
            controls.append(a)
        if np.any(table[:, 0] != table[:, 1]):
            controls.append(b)
        for target in (c, d):
            inputs[target] = tuple(sorted([target, *controls]))
    return [inputs[j] for j in shuffle]
