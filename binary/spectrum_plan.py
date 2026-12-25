"""Integer beam search on a complete 24×24 map, using graph 110 for every move.

The projection is a ranking heuristic. The returned board is always the exact
graph rollout of the returned commands. A miss does not prove unreachability.
"""
from dataclasses import dataclass

import numpy as np

import world126

N = 24
CELLS = N*N
BITS = 12
Q = 1 << BITS
# Rounded up to units of 1/64 bit, flooring probabilities at 1/Q. Python's
# unbounded integer power gives floor(64 log2 p) without floating point.
_COST = np.array([64*BITS+1-(max(1, p)**64).bit_length() for p in range(Q+1)],
                 dtype=np.int64)


@dataclass(frozen=True)
class Plan:
    commands: tuple[int, ...]
    end: np.ndarray
    exact: bool
    expanded: int
    distance: int


class _Flow:
    """Approximate suffix occupancy with two equally likely commands."""

    def __init__(self, links):
        indices = np.arange(CELLS).reshape(N, N)
        # Sentinel cells and edges have zero mass and zero flow respectively.
        self.dest = np.empty((2, CELLS), dtype=np.intp)
        self.rival = np.full_like(self.dest, CELLS)
        incoming = np.full((2, 2, CELLS), 2*CELLS, dtype=np.intp)
        for bit in (0, 1):
            axis = 1-bit
            dest = np.where(links[..., bit], np.roll(indices, -1, axis),
                            np.roll(indices, 1, axis))
            self.dest[bit] = dest.ravel()
            # At most two neighbors can send to a given cell per command.
            for origin, target in enumerate(dest.flat):
                first = incoming[bit, 0, target]
                if first == 2*CELLS:
                    incoming[bit, 0, target] = bit*CELLS+origin
                else:
                    peer = first % CELLS
                    self.rival[bit, peer] = origin
                    self.rival[bit, origin] = peer
                    incoming[bit, 1, target] = bit*CELLS+origin
        self.incoming = incoming.reshape(4, CELLS)

    def project(self, boards, remaining):
        """A move needs an occupied source, an empty target and no rival.

        The three factors are independent only as an approximation. Products
        are at most Q³ = 2**36. Rounding transfers down keeps total outgoing
        mass <= occupancy and incoming <= vacancy. The same rounded transfer
        is added and subtracted, so the projected grain count is conserved.
        """
        mass = np.zeros((len(boards), CELLS+1), dtype=np.int64)
        current = mass[:, :CELLS]
        current[:] = boards.reshape(-1, CELLS)
        current *= Q
        flux = np.zeros((len(boards), 2*CELLS+1), dtype=np.int64)
        edges = flux[:, :-1].reshape(len(boards), 2, CELLS)
        for _ in range(remaining):
            edges[:] = Q-mass[:, self.dest]
            edges *= Q-mass[:, self.rival]
            edges *= current[:, None]
            edges >>= 2*BITS+1  # divide by 2 Q²
            current += flux[:, self.incoming].sum(axis=1)-edges.sum(axis=1)
        return current


def plan(links, start, goal, steps, width=16):
    """Find a word of exactly steps commands, with <= 2*width*steps graph moves.

    A complete Boolean map is required. Keep at most width distinct boards at
    each depth. Rank partial solutions by projected log loss, breaking ties by
    command order. On the last step return the closest retained endpoint by
    Hamming distance. The default search is incomplete beyond five steps.
    """
    links, start, goal = map(np.asarray, (links, start, goal))
    if (links.shape != (N, N, 2) or start.shape != (N, N) or goal.shape != (N, N)
            or any(a.dtype != bool for a in (links, start, goal))):
        raise ValueError('Expected a Boolean 24×24×2 map and two Boolean 24×24 boards')
    if (any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) for n in (steps, width))
            or not 0 <= steps <= 64 or not 1 <= width <= 256):
        raise ValueError('Expected 0–64 steps and beam width 1–256')
    steps, width = int(steps), int(width)
    flow = _Flow(links)
    boards = start[None].astype(np.uint8)
    words = [()]
    expanded = 0
    for remaining in reversed(range(steps)):
        children = np.concatenate([world126.predict(boards, links, bit) for bit in (0, 1)])
        expanded += len(children)
        labels = [word+(bit,) for bit in (0, 1) for word in words]
        # Equal boards at equal depth have exactly the same available futures.
        unique = {}
        for i in sorted(range(len(labels)), key=labels.__getitem__):
            unique.setdefault(children[i].tobytes(), i)
        keep = list(unique.values())
        if not remaining:
            distances = (children != goal).sum((1, 2))
            keep = [min(keep, key=distances.__getitem__)]
        elif len(keep) > width:
            expected = flow.project(children[keep], remaining)
            correct = np.where(goal.ravel(), expected, Q-expected)
            # Loss per board <= 576*64*12, summed in int64.
            costs = _COST[correct].sum(axis=1)
            keep = [keep[i] for i in np.argsort(costs, stable=True)[:width]]
        boards = children[keep]
        words = [labels[i] for i in keep]
    end = boards[0].astype(bool)
    end.setflags(write=False)
    distance = int((end != goal).sum())
    return Plan(words[0], end, distance == 0, expanded, distance)
