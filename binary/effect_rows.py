"""Exact action-conditioned empirical contextual equivalence.

The project's finite substitution rule (docs/context.md) on measured rows.
Silence about an action never certifies two histories as equivalent. Keys
can be nested tuples of bytes, strings and integers. Comparisons, counts,
normalization, interventions and disagreement scores use integers.
"""
from collections import Counter
from math import gcd


def _key(value):
    if type(value) in (int, bytes, str):
        return
    if type(value) is tuple:
        for elem in value:
            _key(elem)
        return
    raise TypeError("keys must be integers, bytes, strings or tuples of these")


def canonical(counts):
    """Retain proportions with multiplicity removed, without division by FP."""
    if not counts or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("empty row or invalid multiplicity")
    divisor = gcd(*counts.values())
    return tuple((o, counts[o] // divisor) for o in sorted(counts, key=repr))


def contrast(left, right):
    """Total variation of joint outcomes as a reduced fraction, or unknown."""
    if not left or not right:
        return None
    a, b = dict(left), dict(right)
    n, m = sum(a.values()), sum(b.values())
    num = sum(abs(a.get(x, 0)*m - b.get(x, 0)*n) for x in a.keys() | b.keys())
    d = gcd(num, 2*n*m)
    return num // d, 2*n*m // d


class EffectTable:
    """Collect, then freeze. One action may represent an ordered sequence.

    A full signature stores a row ID for each admissible action. Contexts
    tied on every normalized row share a signature. Their raw totals remain
    distinct. Missing rows get no voting weight, label or predicted value.
    """
    def __init__(self, actions):
        self.actions = tuple(actions)
        _key(self.actions)
        self._index = {a: i for i, a in enumerate(self.actions)}
        if not self.actions or len(self.actions) != len(self._index):
            raise ValueError("a nonempty, duplicate-free action menu is required")
        self._training = {}
        self._totals = {}
        self._classes = {}
        self._incomplete = {}
        self._rows = []
        self._signatures = []
        self._members = []

    def add(self, history, action, outcome, n=1):
        if self._training is None:
            raise RuntimeError("frozen table")
        _key((history, action, outcome))
        if action not in self._index or type(n) is not int or n < 1:
            raise ValueError("invalid action or count")
        row = self._training.setdefault(history, {}).setdefault(action, Counter())
        row[outcome] += n

    def freeze(self):
        if self._training is None:
            return self
        row_ids, class_ids = {}, {}
        for h, table in self._training.items():
            ids = {}
            for a, counts in table.items():
                normalized = canonical(counts)
                ids[self._index[a]] = row_ids.setdefault(normalized, len(row_ids))
                self._totals[h, a] = sum(counts.values())
            if len(ids) != len(self.actions):
                self._incomplete[h] = ids
                continue
            signature = tuple(ids[i] for i in range(len(self.actions)))
            label = class_ids.setdefault(signature, len(class_ids))
            self._classes[h] = label
            if label == len(self._members):
                self._members.append(h)
        self._rows = tuple(row_ids)
        self._signatures = tuple(class_ids)
        self._training = None
        return self

    def _check(self):
        if self._training is not None:
            raise RuntimeError("freeze before querying")

    def label(self, history):
        self._check()
        return self._classes.get(history)

    def representatives(self):
        self._check()
        return tuple(self._members)

    def support(self, history, action):
        self._check()
        return self._totals.get((history, action), 0)

    def row(self, history, action):
        self._check()
        j = self._index.get(action)
        if j is None:
            return None
        label = self._classes.get(history)
        if label is None:
            k = self._incomplete.get(history, {}).get(j)
            return None if k is None else self._rows[k]
        return self._rows[self._signatures[label][j]]

    def probe(self, first, second):
        """A witness requires two observations, never a gap on one side."""
        for a in self.actions:
            left, right = self.row(first, a), self.row(second, a)
            if left and right and left != right:
                return a
        return None

    def distinguish(self, histories):
        """Action separating most ordered pairs of distinct empirical rows."""
        best, score = None, 0
        histories = tuple(histories)
        for a in self.actions:
            counts = Counter(self.row(h, a) for h in histories)
            if None in counts:
                continue
            pairs = len(histories)**2 - sum(n*n for n in counts.values())
            if pairs > score:
                best, score = a, pairs
        return best, score

    def audit(self):
        self._check()
        return dict(complete=len(self._classes), incomplete=len(self._incomplete),
                    classes=len(self._signatures), merged=len(self._classes)-len(self._signatures),
                    actions=len(self.actions), observations=sum(self._totals.values()),
                    supported_rows=len(self._totals), distinct_rows=len(self._rows))
