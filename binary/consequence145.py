"""An integer predictor of observation bytes conditional on history and action.

Keep every history as a distance anchor. Store a shared outcome histogram only
for histories with identical empirical distributions under *all* trained
actions, with at least two trials per action. Finite tables cannot certify
that the same agreement will hold for unseen interventions.
"""

from collections import Counter, defaultdict
from math import gcd, isqrt

import numpy as np


def _vector(values):
    if not isinstance(values, (tuple, list, bytes)) or not values:
        raise ValueError("Expected a nonempty byte vector")
    if any(type(x) is not int or not 0 <= x <= 255 for x in values):
        raise ValueError("Expected unsigned bytes")
    return bytes(values)


def _action(action):
    if type(action) is not int or action < 0:
        raise ValueError("Expected a nonnegative integer action")
    return action


def _mean(total, n):
    return tuple(((total + n//2)//n).tolist())


class _Bank:
    """Distance search for one action, with one numerator per empirical class."""

    def __init__(self, groups, anchors):
        self.keys = np.asarray([list(key) for key, _, _ in anchors], dtype=np.int16)
        self.ids = np.asarray([group for _, group, _ in anchors], dtype=np.intp)
        self.scale = np.asarray([factor for _, _, factor in anchors], dtype=np.int64)
        self.counts = np.asarray([sum(n for _, n in hist) for hist in groups], dtype=np.int64)
        self.mass = self.counts[self.ids] * self.scale
        self.sums = np.asarray([[sum(y[j]*n for y, n in hist)
                                 for j in range(len(hist[0][0]))] for hist in groups],
                               dtype=np.int64)
        self.k = min(15, isqrt(int(self.mass.sum())))
        self.mean = self.average(slice(None))

    def average(self, indices):
        # Reconstruct exact sums for the selected anchors. Rounding a mean
        # before multiplying by the local sample count would change predictions.
        values = self.sums[self.ids[indices]] * self.scale[indices, None]
        return _mean(values.sum(axis=0), int(self.mass[indices].sum()))

    def nearest(self, context):
        query = np.frombuffer(context, dtype=np.uint8)
        cost = np.abs(self.keys-query).sum(axis=1, dtype=np.int64)
        nearest = int(cost.min())
        cutoff = nearest
        if nearest and self.k > 1:
            # Select by observation count, including all ties. At most k
            # distinct anchors are needed to find the kth observation.
            k = min(self.k, len(cost))
            indices = np.argpartition(cost, k-1)[:k]
            ordered = indices[np.argsort(cost[indices])]
            pos = np.searchsorted(np.cumsum(self.mass[ordered]), self.k)
            cutoff = int(cost[ordered[pos]])
        return cost <= cutoff, nearest


class Consequences:
    """Fit, query and extend a table without any environment-specific inputs."""

    @classmethod
    def fit(cls, rows):
        return cls._fit(Counter((_vector(x), _action(a), _vector(y)) for x, a, y in rows))

    @classmethod
    def _fit(cls, facts):
        if not facts:
            raise ValueError("Need training observations")
        n = sum(facts.values())
        first, _, outcome = next(iter(facts))
        # Signed differences fit int16. All distance sums, weighted outcome
        # sums and round-to-nearest offsets are bounded by 256*max(width,n).
        if max(n, len(first)) >= 1 << 55:
            raise OverflowError("Training set exceeds the signed 64-bit sum bound")
        by_history = defaultdict(lambda: defaultdict(dict))
        actions = set()
        for (x, action, y), count in facts.items():
            if len(x) != len(first) or len(y) != len(outcome):
                raise ValueError("Inconsistent observation dimensions")
            by_history[x][action][y] = count
            actions.add(action)

        model = cls()
        model._width, model._n = len(first), n
        model._groups, model._anchors = [], []
        eligible = {}
        for x, table in sorted(by_history.items()):
            # Removing each histogram's own gcd gives a canonical integer
            # signature. Equality is equivalent to equality by cross products.
            signature, factors = [], []
            supported = table.keys() == actions
            for action, hist in sorted(table.items()):
                factor = gcd(*hist.values())
                supported &= sum(hist.values()) >= 2
                factors.append(factor)
                signature.append((action, tuple((y, count//factor)
                                                for y, count in sorted(hist.items()))))
            signature = tuple(signature)
            group = eligible.get(signature) if supported else None
            if group is None:
                group = len(model._groups)
                model._groups.append(signature)
                if supported:
                    eligible[signature] = group
            model._anchors.append((x, group, tuple(factors)))

        groups, anchors, lookup = defaultdict(list), defaultdict(list), {}
        for i, signature in enumerate(model._groups):
            for action, hist in signature:
                lookup[i, action] = len(groups[action])
                groups[action].append(hist)
        for x, group, factors in model._anchors:
            for (a, _), factor in zip(model._groups[group], factors, strict=True):
                anchors[a].append((x, lookup[group, a], factor))
        model._banks = {a: _Bank(groups[a], anchors[a]) for a in sorted(actions)}
        return model

    def _bank(self, action):
        if _action(action) not in self._banks:
            raise ValueError("Action has no observations")
        return self._banks[action]

    def _nearest(self, context, action):
        key, bank = _vector(context), self._bank(action)
        if len(key) != self._width:
            raise ValueError("Wrong history width")
        mask, cost = bank.nearest(key)
        return bank, mask, cost

    def predict(self, context, action):
        """Use exact observations if present, otherwise local observations."""
        bank, mask, _ = self._nearest(context, action)
        return bank.average(mask)

    def support(self, context, action):
        """Nearest mean byte distance (rounded) and contributing sample count."""
        bank, mask, cost = self._nearest(context, action)
        return (cost + self._width//2)//self._width, int(bank.mass[mask].sum())

    def marginal(self, action):
        """A control that knows the action but cannot see the history."""
        return self._bank(action).mean

    def stats(self):
        size = Counter(i for _, i, _ in self._anchors)
        return dict(rows=self._n, contexts=len(self._anchors), actions=len(self._banks),
                    classes=len(size), merged=len(self._anchors)-len(size),
                    confirmed=sum(n > 1 for n in size.values()))

    def to_dict(self):
        return dict(groups=[[[a, [[y.hex(), n] for y, n in hist]] for a, hist in group]
                            for group in self._groups],
                    anchors=[[x.hex(), i, list(scales)] for x, i, scales in self._anchors])

    @classmethod
    def from_dict(cls, data):
        facts = Counter()
        for key, i, scales in data["anchors"]:
            if type(i) is not int or not 0 <= i < len(data["groups"]):
                raise ValueError("Invalid equivalence class")
            x = _vector(bytes.fromhex(key))
            for (a, hist), scale in zip(data["groups"][i], scales, strict=True):
                if type(scale) is not int or scale <= 0:
                    raise ValueError("Invalid anchor scale")
                for outcome, count in hist:
                    if type(count) is not int or count <= 0:
                        raise ValueError("Invalid outcome frequency")
                    facts[x, _action(a), _vector(bytes.fromhex(outcome))] += count*scale
        return cls._fit(facts)

    def updated(self, rows):
        """Return a new fit. A contradiction can split a formerly shared class."""
        facts = Counter((_vector(x), _action(a), _vector(y)) for x, a, y in rows)
        for x, i, factors in self._anchors:
            for (a, hist), factor in zip(self._groups[i], factors, strict=True):
                for y, count in hist:
                    facts[x, a, y] += count*factor
        return self._fit(facts)
