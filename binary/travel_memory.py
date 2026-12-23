"""065. Predict signed angle changes in milliradians from packed histories."""
from base64 import b64decode, b64encode
from dataclasses import dataclass

import numpy as np

from direct_memory import K, distance, fit as fit_signs


def nearest(cost, labels):
    """Take the middle observation per horizon and joint, resolving ties by row."""
    if (cost.ndim != 2 or cost.shape[1] < K or labels.shape != (cost.shape[1], 2, 2)
            or labels.dtype.kind != 'i'):
        raise ValueError('Expected at least 15 matching signed displacement rows')
    ids = np.argsort(cost, axis=1, kind='stable')[:, :K]
    # With 15 neighbors the eighth value is positive iff the 064 majority is.
    return np.partition(labels[ids], K//2, axis=1)[:, K//2]


def vote(cost, labels):
    """Return predictions in body, horizon, push, joint order."""
    branches = [nearest(d, y) for d, y in zip(np.split(cost, 2, axis=1),
                                              np.split(labels, 2), strict=True)]
    return np.stack(branches, axis=2)


def _compact(keys, cuts):
    # For sorted cuts every coordinate has a run of ones followed by zeros.
    # Seven bits therefore need just the three-bit count for serialization.
    if cuts == 1:
        return keys
    bits = np.unpackbits(keys, axis=1, bitorder='little').reshape(len(keys), 16, 7)
    counts = bits.sum(axis=2, dtype=np.uint8)
    digits = (counts[:, :, None] >> np.arange(3, dtype=np.uint8)) & 1
    return np.packbits(digits.reshape(len(keys), 48), axis=1, bitorder='little')


def _expand(data, n, cuts):
    if cuts == 1:
        return data.reshape(n, 2)
    digits = np.unpackbits(data.reshape(n, 6), axis=1, bitorder='little').reshape(n, 16, 3)
    counts = digits[:, :, 0] + 2*digits[:, :, 1] + 4*digits[:, :, 2]
    bits = counts[:, :, None] > np.arange(7, dtype=np.uint8)
    return np.packbits(bits.reshape(n, 112), axis=1, bitorder='little')


@dataclass(frozen=True)
class Memory:
    thresholds: np.ndarray
    keys: np.ndarray
    labels: np.ndarray

    def predict(self, query, rank=None):
        return vote(distance(self, query, rank), self.labels)

    def export(self):
        keys = _compact(self.keys, self.thresholds.shape[1])
        return dict(thresholds=self.thresholds.tolist(), k=K, n=len(keys),
                    keys=b64encode(keys.tobytes()).decode(),
                    labels=b64encode(self.labels.tobytes()).decode())

    @classmethod
    def restore(cls, obj):
        if not isinstance(obj, dict) or set(obj) != {'n', 'k', 'thresholds', 'keys', 'labels'}:
            raise ValueError('Incomplete stored memory')
        n = obj['n']
        thresholds = np.asarray(obj['thresholds'])
        if (type(n) is not int or n % 2 or n < 2*K or type(obj['k']) is not int or obj['k'] != K
                or thresholds.shape not in ((16, 1), (16, 7)) or thresholds.dtype.kind != 'i'
                or (thresholds[:, 1:] < thresholds[:, :-1]).any()
                or not isinstance(obj['keys'], str) or not isinstance(obj['labels'], str)):
            raise ValueError('Invalid stored memory')
        data = np.frombuffer(b64decode(obj['keys'], validate=True), np.uint8)
        labels = np.frombuffer(b64decode(obj['labels'], validate=True), '<i2')
        return cls(thresholds, _expand(data, n, thresholds.shape[1]), labels.reshape(n, 2, 2))


def fit(x, y, cuts=7):
    """Keep one measured future per history. Negative pushes occupy the first half."""
    if (x.dtype.kind != 'i' or y.dtype.kind != 'i' or (y < -32768).any() or (y > 32767).any()
            or type(cuts) is not int or cuts not in (1, 7)):
        raise ValueError('Expected signed histories, int16-range displacements and 1 or 7 cuts')
    bank = fit_signs(x, y > 0, cuts)
    return Memory(bank.thresholds, bank.keys, y.astype('<i2'))
