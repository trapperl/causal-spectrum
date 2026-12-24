"""128. Exact joint directions under a finite family of command pairings.

The learner gets only before/after panels. A site has directions x and
x XOR mask. We supply the family of masks, never which mask applies.
Every base field x is allowed, ignoring smoothness and median balance.
"""
from dataclasses import dataclass

import numpy as np


N = 12
ZERO = N*N  # an extra graph vertex with value zero
LINKS = (N, N, 2)
PANELS = ((0, 0), (2, 0), (4, 1), (6, 1), (8, 0), (10, 1))


def _pairings():
    """Bit k of each packed constant belongs to pairing k."""
    masks = [np.zeros((N, N), 'u1'), np.ones((N, N), 'u1')]
    # Complementation just adds six to a cyclic offset.
    for coord in np.indices((N, N)):
        masks.extend((coord + d) % N < N//2 for d in range(N))
    packed = [sum(int(v) << k for k, v in enumerate(site))
              for site in np.stack(masks).reshape(len(masks), -1).T]
    return (1 << len(masks)) - 1, ([0]*(ZERO+1), packed + [0])


ALL, SHIFT = _pairings()
SITES = np.arange(ZERO).reshape(N, N)
NEIGHBORS = tuple(list(zip(np.roll(SITES, 1, axis).ravel().tolist(),
                           np.roll(SITES, -1, axis).ravel().tolist()))
                  for axis in (1, 0))


def _add_panel(graph, x, y, bit):
    """Insert equations x_i XOR x_j = rhs, with unary rows using ZERO."""
    shift = SHIFT[bit]
    entered = [b and not a for a, b in zip(x, y)]
    for t, (minus, plus) in enumerate(NEIGHBORS[bit]):
        if x[t]:
            # A departure occurs iff the selected cell was newly filled.
            # When only one candidate filled, we know which way t pointed.
            left = not y[t]
            if entered[minus] == entered[plus]:
                if left != entered[minus]:
                    raise ValueError('Impossible departure')
                continue
            i, j = t, ZERO
            rhs = left ^ entered[minus]
        else:
            # At most two sources. Arrival is exactly proposal parity.
            # The minus source sends on 1, the plus source sends on 0.
            i = minus if x[minus] else ZERO
            j = plus if x[plus] else ZERO
            if i == j:
                if y[t]:
                    raise ValueError('Arrival without a possible sender')
                continue
            rhs = y[t] ^ x[plus]
        packed = (ALL if rhs else 0) ^ shift[i] ^ shift[j]
        graph[i].append((j, packed))
        graph[j].append((i, packed))


@dataclass(frozen=True)
class Solution:
    fixed: np.ndarray  # -1 where either value is possible
    n_masks: int
    free: int         # each surviving mask has exactly 2**free assignments
    _base: np.ndarray
    _group: np.ndarray

    def decode(self, prob):
        """Best consistent map under a product of clipped Bernoulli scores.

        A free component can flip all its links together. The log score
        change is additive. Keep the lowest-index root at zero on a tie,
        then choose the first best pairing. This is a hard completion.
        """
        p = np.asarray(prob, dtype=np.float64)
        if p.shape != LINKS or not ((p >= 0) & (p <= 1)).all():
            raise ValueError('Expected two finite probabilities per site')
        p = np.clip(p.ravel(), 1e-6, 1 - 1e-6)
        odds = np.log(p / (1 - p))
        scores = []
        maps = []
        for base in self._base:
            gain = np.bincount(self._group, weights=np.where(base, -odds, odds))
            flip = gain > 0
            flip[0] = False  # pinned by the ZERO vertex
            answer = base ^ flip[self._group]
            maps.append(answer)
            scores.append((answer * odds).sum())
        return maps[np.argmax(scores)].reshape(LINKS)


def solve(context):
    """Solve one public transcript, before or after the extra observation."""
    data = np.asarray(context)
    if data.shape != (N, N, 12) or not ((data == 0) | (data == 1)).all():
        raise ValueError('Expected a binary 12 by 12 by 12 transcript')
    channels = data.astype('u1', copy=False).reshape(ZERO, 12).T.tolist()
    graph = [[] for _ in range(ZERO+1)]
    for k, bit in PANELS:
        _add_panel(graph, channels[k], channels[k+1], bit)

    # One walk handles every mask. Each vertex is its component root
    # XOR a path constant. A cycle conflict rules out the affected masks.
    group = [-1]*(ZERO+1)
    value = [0]*(ZERO+1)
    valid = ALL
    free = -1
    for root in (ZERO, *range(ZERO)):
        if group[root] != -1:
            continue
        free += 1
        group[root] = free
        stack = [root]
        while stack:
            i = stack.pop()
            for j, rhs in graph[i]:
                candidate = value[i] ^ rhs
                if group[j] == -1:
                    group[j] = free
                    value[j] = candidate
                    stack.append(j)
                else:
                    valid &= ~(value[j] ^ candidate)
    if not valid:
        raise ValueError('No pairing consistent with the panels')

    # Expand only surviving masks. A link is certain iff it is pinned
    # and its value agrees under every surviving pairing.
    packed = np.empty((ZERO, 2), dtype=np.uint32)
    packed[:, 0] = value[:-1]
    packed[:, 1] = packed[:, 0] ^ SHIFT[1][:-1]
    indices = [k for k in range(valid.bit_length()) if (valid >> k) & 1]
    shifts = np.asarray(indices, dtype=np.uint32)[:, None]
    base = ((packed.ravel() >> shifts) & 1).astype('u1')
    groups = np.repeat(np.asarray(group[:-1], dtype=np.intp), 2)
    certain = (groups == 0) & (base == base[0]).all(axis=0)
    fixed = np.where(certain, base[0].astype('i1'), -1)
    return Solution(fixed.reshape(LINKS), len(indices), free, base, groups)
