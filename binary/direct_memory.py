"""064. Learn from signed sensor integers and predict movement with packed bits."""
from base64 import b64decode, b64encode
from dataclasses import dataclass
from time import perf_counter

import numpy as np

K = 15


def _check(x):
    if x.ndim != 2 or x.shape[1] != 16 or x.dtype.kind not in 'iu' or not len(x):
        raise ValueError('Expected complete integer histories')


def pack(x, thresholds):
    _check(x)
    bits = (x[:, :, None] >= thresholds).reshape(len(x), -1)
    return np.packbits(bits, axis=1, bitorder='little')


def _words(packed):
    # At most 48 active bits per positive int64 for a portable CUDA bit count.
    words = np.zeros((len(packed), (packed.shape[1]+5)//6, 8), np.uint8)
    for j in range(words.shape[1]):
        part = packed[:, 6*j:6*j+6]
        words[:, j, :part.shape[1]] = part
    return words.view('<i8')[:, :, 0]


def distance(bank, query, rank=None):
    """Use the shared runner's accounting, bypass its float-based input quantizer."""
    start = perf_counter()
    a = _words(pack(query, bank.thresholds))
    b = _words(bank.keys)
    gpu = None if rank is None else rank.torch
    if gpu is not None:
        from carry_cost import pop48
        q, r = (gpu.from_numpy(v).to('cuda') for v in (a, b))
        score = pop48(q[:, None] ^ r[None]).sum(dim=2).cpu().numpy()
    if gpu is None or rank.verify:
        ref = np.bitwise_count(a[:, None] ^ b[None]).sum(2, dtype=np.int64)
        if gpu is None:
            score = ref
        else:
            np.testing.assert_array_equal(score, ref, strict=True)
    if rank is not None:
        rank.count += score.size
        rank.seconds += perf_counter()-start
    return score


def nearest(cost, labels):
    # A strict majority for each outcome bit, with training order breaking distance ties.
    ids = np.argsort(cost, axis=1, kind='stable')[:, :K]
    return 2*labels[ids].sum(axis=1, dtype=np.int32) > K


def vote(cost, labels):
    branches = [nearest(d, y) for d, y in zip(np.split(cost, 2, axis=1),
                                               np.split(labels, 2), strict=True)]
    return np.stack(branches, axis=2)


@dataclass(frozen=True)
class Memory:
    thresholds: np.ndarray
    keys: np.ndarray
    labels: np.ndarray

    def predict(self, query, rank=None):
        return vote(distance(self, query, rank), self.labels)

    def export(self):
        return dict(thresholds=self.thresholds.tolist(), k=K, n=len(self.keys),
                    keys=b64encode(self.keys.tobytes()).decode(),
                    labels=b64encode(np.packbits(self.labels, bitorder='little').tobytes()).decode())

    @classmethod
    def restore(cls, obj):
        n = obj['n']
        thresholds = np.asarray(obj['thresholds'])
        if (type(n) is not int or n % 2 or n < 2*K or obj['k'] != K
                or thresholds.shape not in ((16, 1), (16, 7)) or thresholds.dtype.kind not in 'iu'
                or (np.diff(thresholds, axis=1) < 0).any()):
            raise ValueError('Invalid stored memory')
        keys = np.frombuffer(b64decode(obj['keys'], validate=True), np.uint8)
        outcomes = np.frombuffer(b64decode(obj['labels'], validate=True), np.uint8)
        labels = np.unpackbits(outcomes, bitorder='little').reshape(n, 2, 2).astype(bool)
        return cls(thresholds, keys.reshape(n, thresholds.size//8), labels)


def fit(x, y, cuts=7):
    """Rows in the first half received negative torque, the second half positive."""
    _check(x)
    if (len(x) < 2*K or len(x) % 2 or y.shape != (len(x), 2, 2)
            or y.dtype != bool or cuts not in (1, 7)):
        raise ValueError('Invalid training history or binary outcome')
    indices = np.arange(1, cuts+1)*len(x)//(cuts+1)
    thresholds = np.sort(x, axis=0)[indices].T.copy()
    return Memory(thresholds, pack(x, thresholds), y.copy())
