"""Learn reusable orthogonal predictors from unlabeled batches of feature pairs.

The learner sees no pixel layout, transformation code, class count or scoring key.
Each batch must contain examples of one common operation.
"""
from dataclasses import dataclass

import numpy as np

RADIUS = .25
LIMIT = 64


def polar(c):
    u, _, vh = np.linalg.svd(c, full_matrices=False)
    return u @ vh


def distance(a, b):
    """Normalized Frobenius distance. Independent random maps score about one."""
    return np.linalg.norm(a - b, axis=(-1, -2)) / np.sqrt(2 * a.shape[-1])


def components(maps, radius=RADIUS):
    """Connect mutually similar batch predictors. A singleton has no replication."""
    adjacency = np.array([distance(maps, q) <= radius for q in maps])
    unseen = set(range(len(maps)))
    while unseen:
        group = {unseen.pop()}
        while True:
            more = unseen.intersection(np.flatnonzero(adjacency[list(group)].any(0)))
            if not more:
                break
            group.update(more)
            unseen.difference_update(more)
        if len(group) >= 2:
            yield sorted(group)


def extend(generators, dim, radius=RADIUS, limit=LIMIT):
    """Enumerate approximate products until no new map appears or the cap binds."""
    found = [np.eye(dim)]
    for a in found:
        for b in generators:
            q = a @ b
            if distance(np.asarray(found), q).min() > radius:
                if len(found) == limit:
                    return np.asarray(found), True
                found.append(q)
    return np.asarray(found), False


@dataclass
class Operators:
    projection: np.ndarray
    primitive: np.ndarray
    operators: np.ndarray
    repeats: np.ndarray
    capped: bool

    def save(self, file):
        np.savez_compressed(file, **vars(self))

    @classmethod
    def load(cls, file):
        with np.load(file, allow_pickle=False) as z:
            return cls(z['projection'], z['primitive'], z['operators'],
                       z['repeats'], bool(z['capped']))


def fit(x, y):
    """Whiten changes about the known no-change origin, then fit row maps XQ ~ Y."""
    if x.shape != y.shape or x.ndim != 3 or min(x.shape) < 2:
        raise ValueError('Expected matched batches, examples and features')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Nonfinite changes')
    d = x.shape[-1]
    moment = np.zeros((d, d))
    for a in (x, y):
        z = a.reshape(-1, d).astype(float)
        moment += z.T @ z / (2 * len(z))
    values, u = np.linalg.eigh(moment)
    values = values[::-1]
    if values[0] <= 1.e-12:
        raise ValueError('No variation')
    floor = values[0] * 1.e-9
    # Detect a signal/noise break, allowing full rank when the features end.
    end = min(d, 128)
    n = min(d - 1, end)
    ratios = values[:n] / np.maximum(values[1:n+1], floor)
    dim = int(np.argmax(ratios)) + 1 if ratios.max() >= 1.8 else end
    w = u[:, -dim:][:, ::-1] / np.sqrt(values[:dim])
    cross = (x @ w).transpose(0, 2, 1) @ (y @ w)
    groups = list(components(polar(cross)))
    primitive = np.asarray([polar(cross[g].sum(0)) for g in groups]).reshape(-1, dim, dim)
    ops, capped = extend(primitive, dim)
    return Operators(w, primitive, ops, np.array(list(map(len, groups)), dtype=int), capped)


def select(before, after, operators):
    """Find the operator that best predicts a second view of each demonstration."""
    candidates = before @ operators
    return np.argmax((candidates * after[None]).sum(-1), axis=0)
