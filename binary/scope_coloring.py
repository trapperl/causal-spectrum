"""118. Split representative grains across two boards, before either answer."""
from itertools import combinations

import numpy as np

import scope_components as components
import scope_parity as parity


N = 48


def stripe(p, q):
    """Return an axis and a band width that reverse color on translation q-p."""
    for axis in (0, 1):
        d = int((q[axis]-p[axis]) % N)
        width = d & -d
        if width and N % (2*width) == 0:
            return axis, width
    return None


def _split(targets, sites):
    """Get a two-color separation from a common unordered shift pair."""
    dest = targets[sites]
    y, x = divmod(sites, N)
    delta = ((dest//N-y[:, None]) % N)*N+(dest % N-x[:, None]) % N
    pair = np.sort(delta, axis=1)
    if not (pair == pair[0]).all():
        return None
    p, q = [divmod(int(k), N) for k in pair[0]]
    proof = stripe(p, q)
    if proof is None:
        return None
    axis, width = proof
    color = ((y, x)[axis]//width) % 2
    return [sites[color == k] for k in (0, 1)], dict(axis=axis, width=width)


def _board(sites):
    x = np.zeros((N, N), 'u1')
    x.flat[sites] = 1
    return x


def forecast(belief, panels):
    """Before responses, count free dimensions and sites after arrivals only."""
    slots = np.flatnonzero(belief.labels[:, 0] != belief.labels[:, 1])
    rows = [(mask, 0) for mask, _ in belief.rows]
    result = []
    for bit, x in panels:
        rows.extend(parity.equations(belief.targets[bit], x))
        parts = components.partition(rows, slots)
        result.append([len(parts), sum(map(len, parts))])
    return result


def design(belief, groups):
    """One grain per free component. Skip a second board if one suffices."""
    if not groups:
        return [], dict(kind='done')
    sites = np.array([c[0] for c in groups])
    for b, opt in enumerate(belief.targets):
        gain, _ = components.readout(groups, opt, sites)
        if gain == len(groups):
            return [(b, _board(sites))], dict(kind='single')
    candidates = []
    for b, opt in enumerate(belief.targets):
        split = _split(opt, sites)
        if split is None:
            continue
        halves, proof = split
        # Among equally complete pairs prefer more sites settled on board one.
        for first, second in (halves, halves[::-1]):
            if not len(first) or not len(second):
                continue
            gain, count = components.readout(groups, opt, first)
            candidates.append(((count, gain, -b), b, first, second, proof))
    if candidates:
        _, b, first, second, proof = max(candidates, key=lambda item: item[0])
        return [(b, _board(first)), (b, _board(second))], dict(kind='stripes', **proof)

    # Mixed displacement pairs need not admit one common stripe. Try the
    # same finite family on both commands and report incomplete recovery.
    best, score = [], (-1, -1)
    for b in (0, 1):
        for axis, coords in enumerate(divmod(sites, N)):
            for width in (1, 2, 4, 8):
                color = (coords//width) % 2
                panels = [(b, _board(sites[color == k])) for k in (0, 1) if (color == k).any()]
                rank, count = forecast(belief, panels)[-1]
                if (-rank, -count) > score or not best:
                    best, score = panels, (-rank, -count)
    return best, dict(kind='mixed')


def shuffle(panels, rng):
    """Match commands, representatives and sizes. Discard the assignment to boards."""
    if len(panels) < 2:
        return panels.copy()
    sites = np.concatenate([np.flatnonzero(x) for _, x in panels])
    if len(np.unique(sites)) != len(sites):
        raise ValueError('Repeated grain in joint design')
    a, b = np.split(rng.permutation(sites), [int(panels[0][1].sum())])
    return [(panels[0][0], _board(a)), (panels[1][0], _board(b))]


def finite_check():
    """Check all unordered pairs of distinct in-window translations."""
    window = [(y, x) for y in range(-6, 7) for x in range(-6, 7) if y or x]
    counts = {}
    for p, q in combinations(window, 2):
        axis, width = stripe(p, q)
        if any((i//width) % 2 == (((i+q[axis]-p[axis]) % N)//width) % 2 for i in range(N)):
            raise ValueError('Color did not reverse')
        counts[str(width)] = counts.get(str(width), 0)+1
    return counts

