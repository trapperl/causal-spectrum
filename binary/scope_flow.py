"""119. Rank exact prefixes by approximate grain flow through their suffixes."""
from hashlib import sha256

import numpy as np

import certify118
import extend_inputs as grid
import reach_branch
import scope_design as design


def _rivals(route):
    """Group senders by destination. Each origin skips itself in its group."""
    order = np.argsort(route, kind='stable')
    degree = np.bincount(route, minlength=route.size)
    offsets = np.cumsum(degree)-degree
    rank = np.empty_like(route)
    rank[order] = np.arange(route.size)-offsets[route[order]]
    for j in range(1, int(degree.max())):
        active = np.flatnonzero(degree[route] > j)
        target = route[active]
        rival = order[offsets[target]+(rank[active]+j) % degree[target]]
        yield active, rival


class Flow:
    """Project occupancy marginals under equally likely future commands.

    Estimate successful moves using independent Bernoulli site occupations
    at each step. Exact at one step on a known board. Later correlations
    are dropped, so use the projection only to order candidate prefixes.
    """
    def __init__(self, routes, start):
        self.routes = np.asarray(routes, dtype=np.intp)
        self.free = (start.ravel() != 2).astype(float)
        self.rivals = [list(_rivals(r)) for r in self.routes]

    def project(self, boards, remaining):
        n = self.free.size
        mass = (boards.reshape(-1, n) == 1).astype(float)
        keys = [np.ravel(route + n*np.arange(len(mass))[:, None]) for route in self.routes]
        for _ in range(remaining):
            vacancy = self.free-mass
            absent = 1.-mass
            after = mass.copy()
            for route, rivals, dest in zip(self.routes, self.rivals, keys, strict=True):
                flux = .5*mass*vacancy[:, route]
                for active, rival in rivals:
                    flux[:, active] *= absent[:, rival]
                after -= flux
                after += np.bincount(dest, weights=flux.ravel(),
                                     minlength=mass.size).reshape(mass.shape)
            mass = after
        return mass.reshape(boards.shape)


FIELDS = (grid.MIDDLE, 0, 1, 2)


def _compile(graph, bit):
    """Evaluate the frozen graph once per distinct local feature tuple."""
    entries = np.indices((3,)*4, dtype='u1').reshape(4, -1)
    values = dict(zip(FIELDS, entries, strict=True))
    values[grid.CMD] = np.full(81, bit, 'u1')
    return np.broadcast_to(reach_branch.apply(graph, values.__getitem__), (81,))


def _advance(table, boards, route, bit):
    features = design.patches._features(boards, route, bit)
    code = features[FIELDS[0]].copy()
    for key in FIELDS[1:]:
        code *= 3
        code += features[key]
    return table[code].reshape(boards.shape)


def plan(graph, routes, start, goal, depth=24, width=8, method='flow'):
    """Return one command word (most significant bit first), its forecast and work.

    A transition is one exact graph step on one board. An estimate is one
    full two-command mixture update for one board. Count batched items
    individually. The trace hashes retained uint64 words in rank order.
    """
    if not 1 <= depth <= 63 or width < 1 or method not in ('flow', 'hamming'):
        raise ValueError('Invalid horizon, beam width or ranking method')
    if (start.shape != (design.N, design.N) or goal.shape != start.shape or
            np.shape(routes) != (2, start.size)):
        raise ValueError('Expected two routes and two square boards')
    if method == 'flow':
        certify118.audit(graph)
        flow = Flow(routes, start)

    tables = [_compile(graph, b) for b in (0, 1)]
    trace = sha256()
    boards = start[None]
    words = np.array([0], dtype='<u8')
    transitions = estimates = 0
    for remaining in reversed(range(depth)):
        children = np.concatenate([_advance(tables[b], boards, routes[b], b)
                                   for b in (0, 1)])
        labels = np.concatenate((2*words, 2*words+1))
        transitions += len(labels)
        if remaining and method == 'flow':
            expected = flow.project(children, remaining)
            scores = ((expected-(goal == 1))**2).sum((1, 2))
            estimates += len(labels)*remaining
        else:
            scores = (children != goal).sum((1, 2))
        keep = np.lexsort((labels, scores))[:width]
        words, boards = labels[keep], children[keep]
        trace.update(words.astype('<u8', copy=False).tobytes())

    boards.setflags(write=False)
    return int(words[0]), boards[0], dict(transitions=transitions, estimates=estimates,
                                          leaves=len(labels), digest=trace.hexdigest())
