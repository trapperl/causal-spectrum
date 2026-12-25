"""Necessary conditions for reaching a board, independent of the time remaining.

Under either command a grain stays put or follows one directed edge. A set
closed under both edges can therefore gain grains but cannot lose them. Every
vertex's full forward closure is such a set, as is the complement of its
backward closure. Test both families, including the starting vertex in each
closure. An accepted board may still be impossible.
"""
import numpy as np

N = 24
CELLS = N*N
WORDS = CELLS//64


def _binary(x, shape):
    x = np.asarray(x)
    if (x.shape != shape or x.dtype.kind not in 'bu'
            or (x.dtype.kind == 'u' and (x > 1).any())):
        raise ValueError(f'Expected binary boards of shape {shape}')
    return x


def _pack(rows):
    return np.packbits(rows, axis=-1, bitorder='little').view('u8')


def _closed_sets(links):
    """Propagate packed vertex sets until the directed closure is complete."""
    sites = np.arange(CELLS).reshape(N, N)
    h, v = [np.where(links[..., b], np.roll(sites, -1, 1-b),
                     np.roll(sites, 1, 1-b)).ravel() for b in (0, 1)]
    forward = _pack(np.eye(CELLS, dtype=bool))
    while True:
        updated = forward | forward[h] | forward[v]
        if np.array_equal(forward, updated):
            break
        forward = updated
    # The transpose contains all vertices that can reach the row's vertex.
    backward = np.unpackbits(forward.view('u1'), axis=1, bitorder='little').T
    both = np.concatenate((forward, ~_pack(np.ascontiguousarray(backward))))
    return np.unique(both.view(f'V{CELLS//8}')).view('u8').reshape(-1, WORDS)


class Cuts:
    """Reject impossible boards under the supplied map, never rank survivors."""

    def __init__(self, links, goal):
        links = _binary(links, (N, N, 2))
        goal = _binary(goal, (N, N))
        target = _pack(goal.ravel())
        sets = _closed_sets(links)
        self.total = int(goal.sum())
        limits = np.bitwise_count(sets & target).sum(1, dtype=np.int16)
        # The total count already enforces these tautological inequalities.
        useful = (limits < self.total) & (limits < np.bitwise_count(sets).sum(1))
        self.masks = np.asfortranarray(sets[useful])
        self.limits = limits[useful]

    def live(self, boards):
        """Return one Boolean per board. False certifies no exact continuation."""
        boards = np.asarray(boards)
        if boards.ndim != 3:
            raise ValueError('Expected a batch of 24×24 boards')
        n = len(boards)
        x = _pack(_binary(boards, (n, N, N)).reshape(n, CELLS))
        keep = np.bitwise_count(x).sum(1) == self.total
        # Bound the temporary workspace for larger batches. All counts <= 576.
        for i in range(0, n, 128):
            block = x[i:i+128]
            counts = np.zeros((len(block), len(self.masks)), dtype=np.int16)
            for cells, masks in zip(block.T, self.masks.T, strict=True):
                counts += np.bitwise_count(cells[:, None] & masks)
            keep[i:i+128] &= (counts <= self.limits).all(1)
        return keep
