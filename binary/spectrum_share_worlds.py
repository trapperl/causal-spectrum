"""Private fixture for paired transfer. Nothing here is imported by the learner."""
from dataclasses import dataclass

import numpy as np

import spectrum_demo as demo
import spectrum_choice_worlds as env


@dataclass
class Layout:
    links: np.ndarray
    start: np.ndarray
    goal: np.ndarray
    kind: str

    def read(self, x, cmd):
        return env.reply(self.links, cmd, x)


def source(seed, role):
    if role not in ('a', 'b'):
        raise ValueError('Unknown source')
    return demo._layout(seed, 1) if role == 'a' else demo._layout(seed+1000000, 2)


def targets(seed):
    a, b = [np.logical_xor.reduce(source(seed, who), axis=2) for who in 'ab']
    rng = np.random.default_rng([seed, 913])
    kinds = rng.permutation(['mixed']*10+['changed', 'unrelated'])
    for i, kind in enumerate(kinds):
        # Each column has a hidden source and its own cyclic offset. Both
        # settings are sampled anew on every target. No order is supplied.
        horizontal = demo._bits(seed, 150+i)
        selected = rng.integers(0, 2, 24)
        offsets = 6*rng.integers(0, 4, 24)
        relation = np.column_stack([np.roll((a, b)[k][:, c], offsets[c])
                                    for c, k in enumerate(selected)])
        if kind == 'unrelated':
            relation = demo._bits(seed, 250+i)
        elif kind == 'changed':
            relation.flat[rng.choice(576, 6, replace=False)] ^= True
        links = np.stack([horizontal, horizontal ^ relation], axis=-1)
        start, hidden = demo._challenge(seed, 350+2*i)
        goal = demo._replay(links, start, hidden)[-1]
        yield Layout(links, start, goal, str(kind))
