"""A matched intervention panel. Only visible observations enter training."""
from itertools import product

import numpy as np

N_ACTIONS = 4
SIDE = 16
PIXELS = SIDE**2
STATES = np.array(list(product((-1, 1), repeat=N_ACTIONS)), dtype=np.float32)
# Every quadrant has a 2 x 2 lamp. Each lamp has 16 possible positions.
BASE = np.array([17, 25, 145, 153])
OFFSETS = np.array([0, 1, 16, 17])


def split_layouts():
    """Partition by the joint placement, before drawing any textures or cues."""
    codes = np.random.default_rng(104729).permutation(16**4)[:384]
    layouts = (codes[:, None] // (16 ** np.arange(4))) % 16
    return dict(train=layouts[:192], validation=layouts[192:256], test=layouts[256:])


def render(layouts, textures, times, states, hide=False):
    """Return histories [B,4,256], observed futures [B,4 actions,256].

    A pulse may occur at any of the first three times. The fourth frame is
    always neutral. From that point, each button can be pressed independently.
    """
    b = len(states)
    rows = np.arange(b)[:, None, None]
    lamp = BASE + 16 * (layouts // 4) + layouts % 4
    index = lamp[:, :, None] + OFFSETS
    rest = textures.copy()
    rest[rows, index] = 0.25
    history = np.repeat(rest[:, None, :], 4, axis=1)
    if not hide:
        history[rows, times[:, :, None], index] += states[:, :, None]
    future = np.repeat(rest[:, None, :], N_ACTIONS, axis=1)
    future[rows, np.arange(N_ACTIONS)[None, :, None], index] += states[:, :, None]
    return history, future


def nuisance(rng, n):
    coarse = rng.uniform(-0.25, 0.25, (n, 8, 8)).astype(np.float32)
    textures = coarse.repeat(2, axis=1).repeat(2, axis=2).reshape(n, PIXELS)
    return textures, rng.integers(3, size=(n, N_ACTIONS))


def train_batch(rng, layouts, batch):
    if batch <= 0 or batch % len(STATES):
        raise ValueError('The batch size must be a positive multiple of 16.')
    selected = layouts[rng.integers(len(layouts), size=batch)]
    texture, timing = nuisance(rng, batch)
    states = rng.permutation(np.tile(STATES, (batch // len(STATES), 1)))
    return render(selected, texture, timing, states)


def panel(layouts, seed):
    """All 16 signatures on identical scenery, plus both future candidates.

    For an evaluation scene only, candidate 0 is the dim response and
    candidate 1 the bright response. Predictions never receive candidates.
    """
    texture, timing = nuisance(np.random.default_rng(seed), len(layouts))
    def repeat(x):
        return x.repeat(len(STATES), axis=0)
    history, future = render(repeat(layouts), repeat(texture), repeat(timing),
                             np.tile(STATES, (len(layouts), 1)))
    shape = (len(layouts), len(STATES), N_ACTIONS, PIXELS)
    candidates = future.reshape(shape)[:, [0, -1]]
    return history, candidates


def observed_effects(history, future):
    """Read the sign of the visible brightness change for each action."""
    return np.sign((future - history[:, -1:, :]).sum(axis=-1))
