"""Learn grouping and response classes from byte images of the four-switch rig.

The only supplied readout is the sign of total future brightness change.
No layout, state, panel ordering or candidate image enters prediction.
"""
from collections import Counter, defaultdict

import numpy as np

from effect_rows import EffectTable, canonical, contrast


def _check(data):
    if (not isinstance(data, np.ndarray) or data.dtype != np.uint8
            or data.ndim != 3 or data.shape[1:] != (4, 256) or not len(data)):
        raise ValueError('expected nonempty uint8 panels (n,4,256)')


def _events(history):
    _check(history)
    delta = history[:, :-1].astype(np.int16) - history[:, -1:, :]
    i, t, p = np.nonzero(delta)
    up = (delta[i, t, p] > 0).astype(np.int8)
    return i, t, p, up


def _groups(actions, events, target):
    """Select pixels by exact action-specific response contrasts, no thresholds."""
    i, _, p, up = events
    question = 2*p + up
    evidence = EffectTable(actions)
    for action in actions:
        # Up and down are separate questions. Outcomes are measured after acting.
        counts = np.bincount(3*question + (target[i, action] + 1))
        for k in np.flatnonzero(counts).tolist():
            evidence.add(k // 3, action, k % 3 - 1, int(counts[k]))
    evidence.freeze()
    groups, witnesses = [], []
    for a in actions:
        selected, best = [], (0, 1)
        for pixel in range(256):
            lo = evidence.row(2*pixel, a)
            hi = evidence.row(2*pixel+1, a)
            if lo is None or hi is None:
                continue
            num, den = contrast(lo, hi)
            gap = num*best[1] - best[0]*den
            if gap > 0:
                selected, best = [], (num, den)
            if gap >= 0 and num:
                selected.append(pixel)
        groups.append(selected)
        if selected:
            k = 2*selected[0]
            witnesses.append(dict(action=a, pixel=k//2, contrast=best,
                                  lower=evidence.row(k, a), higher=evidence.row(k+1, a),
                                  support=[evidence.support(v, a) for v in (k, k+1)]))
    return groups, witnesses


def _keys(size, events, groups):
    # Retain event timing and polarity per discovered block. Coordinates
    # within it are interchangeable by design, before empirical checks.
    reverse = [[] for _ in range(256)]
    for block, slots in enumerate(groups):
        for p in slots:
            reverse[p].append(block)
    records = [[bytearray() for _ in groups] for _ in range(size)]
    for i, t, p, up in zip(*(v.tolist() for v in events)):
        for b in reverse[p]:
            records[i][b].append(2*t + up)
    return [tuple(bytes(sorted(buf)) for buf in row) for row in records]


def _readout(row):
    if not row:
        return 0
    vote = sum(value * count for value, count in row)
    return (vote > 0) - (vote < 0)


class Switches:
    def __init__(self, history, future, pooled=False):
        _check(history)
        _check(future)
        if len(history) != len(future):
            raise ValueError('training panels differ in length')
        self.actions = tuple(range(future.shape[1]))
        effects = np.sign((future.astype(np.int16) - history[:, -1:, :]).sum(axis=2))
        events = _events(history)
        if pooled:
            self.groups, self.witnesses = [list(range(256))], []
        else:
            self.groups, self.witnesses = _groups(self.actions, events, effects)
        keys = _keys(len(history), events, self.groups)
        raw = defaultdict(Counter)
        for key, outcomes in zip(keys, effects.tolist()):
            for a, y in enumerate(outcomes):
                raw[key, a][y] += 1
        self.table = EffectTable(self.actions)
        for (key, a), counts in raw.items():
            for y, n in counts.items():
                self.table.add(key, a, y, n)
        self.table.freeze()
        # Exhaustive on the empirical table. Compare distributions, not modes.
        for (key, a), counts in raw.items():
            if (self.table.row(key, a) != canonical(counts)
                    or self.table.support(key, a) != sum(counts.values())):
                raise AssertionError('substitution changed training evidence')

    def predict(self, history):
        """Signs for each action. An unseen history or a tie yields zero."""
        keys = _keys(len(history), _events(history), self.groups)
        return np.array([[_readout(self.table.row(key, a)) for a in self.actions]
                         for key in keys], dtype=np.int8)

    def probes(self):
        """Select actions separating the most pairs of candidate response classes.

        This diagnostic tree operates on known response distributions. A single
        observed outcome identifies a branch only for deterministic rows.
        """
        def tree(reps):
            if len(reps) == 1:
                return self.table.label(reps[0])
            act, score = self.table.distinguish(reps)
            if act is None:
                raise AssertionError('distinct full classes lack a witness')
            children = defaultdict(list)
            for key in reps:
                children[self.table.row(key, act)].append(key)
            return dict(action=act, separated=score,
                        branches=[(row, tree(rest)) for row, rest in children.items()])
        return tree(self.table.representatives())
