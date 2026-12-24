"""Additional 118 check. Exhaust the local graph inputs on synthetic boards.

This is separate from the frozen score. The check covers the transition
function conditional on correct routes. It cannot establish a route itself.
"""
from itertools import product
import json

import numpy as np

import extend_inputs as grid
import scope_design as design
import scope_patches as patches


def audit(graph):
    # Every source grain contributes to its target count, even when the
    # target is occupied. Thus a zero target count is impossible for a grain.
    cases = np.array([case for case in product(range(3), repeat=4)
                      if not (case[0] == 1 and case[-1] == 0)], int)
    state, incoming, landing, competitors = cases.T
    expected = np.where(state == 0, incoming == 1,
                        np.where(state == 2, 2, ~((landing == 0) & (competitors == 1))))
    # Site 0 points at 1. Sites 2,3 send to 0 and 4,5 can also send to 1.
    # All other sites point elsewhere. No specific material layout assumed.
    routes = np.full(patches.CELLS, 7, dtype=int)
    routes[:6] = (1, 7, 0, 0, 1, 1)
    x = np.zeros((len(cases), patches.CELLS), 'u1')
    x[:, :2] = cases[:, (0, 2)]
    x[:, 2:4] = np.arange(2) < incoming[:, None]
    x[:, 4:6] = np.arange(2) < (competitors-(state == 1))[:, None]
    x = x.reshape(len(cases), patches.N, patches.N)
    for bit in (0, 1):
        prepared = patches._features(x, routes, bit)
        observed = np.stack([prepared[k].reshape(len(cases), -1)[:, 0]
                             for k in (grid.MIDDLE, 0, 1, 2)], axis=1)
        if not np.array_equal(cases, observed):
            raise ValueError('Router did not realize the requested local inputs')
        result = design.predict(graph, x, routes, bit)
        if not np.array_equal(result[:, 0, 0], expected):
            raise ValueError('Frozen graph contradicts the local transition')
    root, nodes = graph
    return dict(graph_110=design.ORIGIN, bytes=2+nodes.nbytes, root=int(root),
                commands=2, per_command=len(cases), total=2*len(cases),
                input_counts=dict(empty=54, grain=36, obstacle=54))


if __name__ == '__main__':
    print(json.dumps(audit(design.frozen()), sort_keys=True))

