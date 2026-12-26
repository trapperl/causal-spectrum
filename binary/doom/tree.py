"""Small integer tree for joint action and three-bit observation forecasts.

Rows are pre-action histories. The action is part of the target, never an input
to the split selector. The joint histogram gives both action frequencies and
a separate outcome histogram conditional on each observed action.

The optional merge is conservative. It shares leaves with exactly proportional
joint counts, checking one more feature at a time for evidence against pooling.
It does not infer agreement from a tolerance test or implement full closure.
"""
from dataclasses import dataclass
from operator import index

import numpy as np


_WIDTH = 64
_SCALE = 4096
_MAX_ROWS = 1 << 23
_MAX_ACTIONS = 64
_MAX_DEPTH = 10
_SHORTLIST = 8


def _bounded(values, shape, limit):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= limit:
        raise ValueError(f"expected integer array {shape} with values in [0, {limit})")
    return a


def _histograms(x, y, k, branches):
    """Integer tallies for each (feature, answer, joint target) triple."""
    count = x.shape[1]
    size = count * branches * k
    offsets = np.arange(count, dtype=np.int32) * (branches * k)
    hist = np.zeros(size, dtype=np.int64)
    for start in range(0, len(y), 32768):
        block = slice(start, start + 32768)
        tags = np.multiply(x[block], k, dtype=np.int32)
        tags += offsets
        tags += y[block, None]
        hist += np.bincount(tags.ravel(), minlength=size)
    return hist.reshape(count, branches, k)


def _purity(h):
    # For each question sum the squared class counts divided by branch size.
    # n <= 2**23, sum(c**2) <= n**2, scaled numerator <= 2**58.
    # Empty branches contribute zero. Scores sum to at most n * 4096.
    total = h.sum(axis=-1)
    squared = (h * h).sum(axis=-1)
    return ((squared * _SCALE) // np.maximum(total, 1)).sum(axis=-1)


def _choose(x, y, k, counts):
    h = _histograms(x, y, k, 3)
    degrees = np.count_nonzero(h.sum(axis=2), axis=1) - 1
    # Penalize extra branches by two examples each, capped for small tables.
    cost = min(2 * _SCALE, (len(y) * _SCALE) // 16)
    scores = _purity(h) - cost * degrees
    order = np.argsort(-scores, kind="stable")
    active = [int(i) for i in order if degrees[i] > 0]
    if not active:
        return ()
    f = active[0]
    base = int(_purity(counts[None, :]))
    best = max(base, int(scores[f]))
    chosen = (f,) if scores[f] > base else ()
    # Search up to 28 pairs. Break ties in favor of a single feature.
    if len(active) > 1 and best < len(y) * _SCALE - 2 * cost:
        ids = np.asarray(active[:_SHORTLIST], dtype=np.intp)
        a, b = np.triu_indices(len(ids), 1)
        pairs = x[:, ids[a]] * 3 + x[:, ids[b]]
        hh = _histograms(pairs, y, k, 9)
        extra = np.count_nonzero(hh.sum(axis=2), axis=1) - 1
        joint = _purity(hh) - cost * extra
        j = int(joint.argmax())
        if joint[j] > best:
            chosen = (int(ids[a[j]]), int(ids[b[j]]))
    return chosen


def _signature(x, y, k, counts):
    # A constant answer inside a leaf gives no further distinction. Every
    # variable feature must have the same observed branches and the same
    # normalized joint counts on each branch. Pure leaves need no extra test.
    base = (counts // np.gcd.reduce(counts)).tobytes()
    if np.count_nonzero(counts) == 1:
        return (base,)
    h = _histograms(x, y, k, 3)
    ids = np.flatnonzero(np.count_nonzero(h.sum(axis=2), axis=1) > 1)
    # Omit absent classes. The normalized base already records their indices.
    present = np.flatnonzero(counts)
    table = h[ids][:, :, present]
    table //= np.maximum(np.gcd.reduce(table, axis=2, keepdims=True), 1)
    return base, ids.tobytes(), table.tobytes()


def _bins(labels, counts):
    result = {}
    for i in np.flatnonzero(counts):
        action, outcome = divmod(int(labels[i]), 8)
        result.setdefault(action, [0] * 8)[outcome] = int(counts[i])
    return {a: tuple(v) for a, v in result.items()}


@dataclass
class _Node:
    counts: dict
    features: tuple = ()
    children: tuple = ()


class Tree:
    """Ternary decision tree or shared-leaf graph. Missing actions are absent."""

    def __init__(self):
        self.nodes = []
        self.merges = 0

    @classmethod
    def fit(cls, rows, actions, outcomes, merge=False):
        n = len(rows)
        if not 0 < n <= _MAX_ROWS:
            raise ValueError(f"expected 1 to {_MAX_ROWS} examples")
        x = _bounded(rows, (n, _WIDTH), 3).astype(np.uint8, copy=False)
        a = _bounded(actions, (n,), 1 << 31).astype(np.int64, copy=False)
        o = _bounded(outcomes, (n,), 8).astype(np.int64, copy=False)
        labels, target = np.unique(a * 8 + o, return_inverse=True)
        if len(np.unique(labels // 8)) > _MAX_ACTIONS:
            raise ValueError("at most 64 distinct action IDs")
        target = target.astype(np.int32)
        k = len(labels)
        tree = cls()
        leaves = {}

        def build(indices, depth):
            y = target[indices]
            counts = np.bincount(y, minlength=k)
            bins = _bins(labels, counts)
            cols = ()
            if depth < _MAX_DEPTH and np.count_nonzero(counts) > 1:
                cols = _choose(x[indices], y, k, counts)
            if merge and not cols:
                key = _signature(x[indices], y, k, counts)
                if key in leaves:
                    node_id = leaves[key]
                    saved = tree.nodes[node_id].counts
                    for action, values in bins.items():
                        saved[action] = tuple(p + q for p, q in zip(saved[action], values))
                    tree.merges += 1
                    return node_id
                leaves[key] = len(tree.nodes)
            node_id = len(tree.nodes)
            node = _Node(bins, cols)
            tree.nodes.append(node)
            if cols:
                answers = x[indices, cols[0]]
                if len(cols) == 2:
                    answers = answers * 3 + x[indices, cols[1]]
                children = [-1] * (3 ** len(cols))
                for answer in np.unique(answers):
                    children[answer] = build(indices[answers == answer], depth + 1)
                node.children = tuple(children)
            return node_id

        build(np.arange(n), 0)
        return tree

    def predict_with_trace(self, row):
        """Return (observed counts, node index, backed off on an unseen branch)."""
        values = tuple(map(index, row))
        if len(values) != _WIDTH or min(values) < 0 or max(values) >= 3:
            raise ValueError("expected 64 ternary values")
        i = 0
        for _ in range(_MAX_DEPTH + 1):
            node = self.nodes[i]
            if not node.features:
                return node.counts.copy(), i, False
            answer = 0
            for f in node.features:
                answer = 3 * answer + values[f]
            child = node.children[answer]
            if child == -1:
                return node.counts.copy(), i, True
            i = child
        raise ValueError("checkpoint exceeds depth limit")

    def predict(self, row):
        return self.predict_with_trace(row)[0]

    def to_dict(self):
        return {
            "version": 1, "merges": self.merges,
            "nodes": [
                {"counts": [[a, list(v)] for a, v in sorted(node.counts.items())],
                 "features": list(node.features), "children": list(node.children)}
                for node in self.nodes
            ],
        }

    @classmethod
    def from_dict(cls, d):
        if d["version"] != 1 or not d["nodes"]:
            raise ValueError("unsupported or empty tree")
        tree = cls()
        tree.merges = index(d["merges"])
        for raw in d["nodes"]:
            counts = {index(a): tuple(map(index, v)) for a, v in raw["counts"]}
            cols = tuple(map(index, raw["features"]))
            children = tuple(map(index, raw["children"]))
            if (not counts or len(counts) != len(raw["counts"]) or len(counts) > _MAX_ACTIONS
                    or any(not 0 <= a < 1 << 31 or len(v) != 8 or min(v) < 0 or not sum(v)
                           for a, v in counts.items())
                    or sum(map(sum, counts.values())) > _MAX_ROWS
                    or len(cols) > 2 or any(not 0 <= f < _WIDTH for f in cols)
                    or len(children) != (3 ** len(cols) if cols else 0)
                    or any(not -1 <= i < len(d["nodes"]) for i in children)):
                raise ValueError("invalid node")
            tree.nodes.append(_Node(counts, cols, children))
        return tree
