"""Private test of two composable direction changes, with the original controls."""
import numpy as np

import spectrum_demo as demo
from spectrum_share_worlds import Layout, source


def targets(seed):
    a, b = [np.logical_xor.reduce(source(seed, who), axis=2) for who in 'ab']
    rng = np.random.default_rng([seed, 914])
    kinds = rng.permutation(['mixed']*10+['changed', 'unrelated'])
    for i, kind in enumerate(kinds):
        horizontal = demo._bits(seed, 150+i)
        x, y = 6*rng.integers(0, 4, (2, 24))
        rel = np.column_stack([np.roll(a[:, c], x[c]) ^ np.roll(b[:, c], y[c])
                               for c in range(24)])
        if kind == 'unrelated':
            rel = demo._bits(seed, 250+i)
        elif kind == 'changed':
            rel.flat[rng.choice(576, 6, replace=False)] ^= True
        links = np.stack([horizontal, horizontal ^ rel], axis=-1)
        start, hidden = demo._challenge(seed, 350+2*i)
        goal = demo._replay(links, start, hidden)[-1]
        yield Layout(links, start, goal, str(kind))
