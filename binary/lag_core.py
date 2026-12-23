"""Learn predictive byte positions using training rows alone, then use the 070–072 voter."""
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

import shared_run


SAMPLE = 8192
SCALE = 65536


def _quality(key, labels, classes, span):
    """Scaled same-label pair score with two extra counts per context."""
    if span*classes <= 32768:
        counts = np.bincount(key*classes+labels, minlength=span*classes).reshape(-1, classes)
        sizes = counts.sum(axis=1)
        # SCORE is bounded by SAMPLE * SCALE. Keep all intermediate values in int64.
        return int(((counts*(counts-1)).sum(axis=1)*SCALE // (sizes+1)).sum())
    # Each nonzero (context, byte) bin contributes the number of ordered
    # pairs with equal targets. Group the contributions before rounding.
    ids, count = np.unique(key*classes+labels, return_counts=True)
    contexts = ids // classes
    first = np.r_[0, np.flatnonzero(contexts[1:] != contexts[:-1])+1]
    pairs = np.add.reduceat(count*(count-1), first)
    sizes = np.add.reduceat(count, first)
    return int((pairs*SCALE // (sizes+1)).sum())


def _rows(x, y):
    if (not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.ndim != 2 or
            not x.size or not isinstance(y, np.ndarray) or y.dtype != np.uint8 or
            y.shape != (len(x),)):
        raise ValueError('Expected a byte matrix with one target byte per row')


def select(x, y, count, seed):
    """Greedy conditional agreement. Break ties by a seeded permutation."""
    _rows(x, y)
    if not 1 <= count <= x.shape[1]:
        raise ValueError('Invalid number of columns')
    if len(x) > SAMPLE:
        ids = np.random.default_rng(seed).choice(len(x), SAMPLE, replace=False)
        x, y = x[ids], y[ids]
    columns = np.ascontiguousarray(x.T, dtype=np.int64)
    labels = y.astype(np.int64)
    classes = int(labels.max())+1
    radix = int(columns.max())+1
    prefix = np.zeros(len(y), np.int64)
    available = np.random.default_rng([seed, 9187]).permutation(len(columns)).tolist()
    chosen = []
    for _ in range(count):
        base = prefix*radix
        span = int(base.max())+radix
        j = max(available, key=lambda i: _quality(base+columns[i], labels, classes, span))
        chosen.append(j)
        available.remove(j)
        prefix = np.unique(base+columns[j], return_inverse=True)[1]
    return tuple(chosen)


class ByteModel:
    """An absent training byte receives only the constant unit prior."""
    def __init__(self, model, used, targets, width):
        self.model = model
        self.used, self.targets, self.width = used, targets, width
        self.trace = sha256()

    def _active(self, x):
        if x.ndim != 2 or x.shape[1] != self.width or x.dtype != np.uint8 or not len(x):
            raise ValueError('Invalid byte query')
        return self.model.scores(np.ascontiguousarray(x[:, self.used]))

    def predict(self, x):
        # At least one observed class has prior > 1, since at most 256 classes
        # divide a prior mass of 65536. Omitted codes always score exactly one.
        return self.targets[self._active(x).argmax(1)]

    def scores(self, x):
        small = self._active(x)
        # Keep all 256 outcomes possible without fitting and transferring dead columns.
        out = np.ones((len(x), 256), np.int64)
        out[:, self.targets] = small
        self.trace.update(memoryview(out.astype('<i8', copy=False)).cast('B'))
        self.model.record['byte_votes_sha256'] = self.trace.hexdigest()
        shared_run.host_peak()
        return out


class Experiment:
    def __init__(self, device):
        self.backend = shared_run.Experiment(device)
        self.records = self.backend.records
        self.selections = []
        self.search_ns = 0

    def select(self, x, y, count, seed):
        start = perf_counter_ns()
        chosen = select(x, y, count, seed)
        self.search_ns += perf_counter_ns()-start
        self.selections.append(dict(seed=int(seed), rows=len(x), candidates=x.shape[1],
                                    selected=list(chosen)))
        return chosen

    def fit(self, name, x, y, groups, alphabet):
        _rows(x, y)
        used = np.unique([v for group in groups for v in group])
        if not len(used) or used.min() < 0 or used.max() >= x.shape[1]:
            raise ValueError('Invalid feature index')
        addresses = {int(j):i for i, j in enumerate(used)}
        compact = [tuple(addresses[j] for j in group) for group in groups]
        targets, codes = np.unique(y, return_inverse=True)
        if len(targets) < 2:
            raise ValueError('Two or more training labels required')
        selected = np.ascontiguousarray(x[:, used])
        fitted = self.backend.fit(name, selected, codes.astype(np.uint8), compact, alphabet, len(targets))
        fitted.record.update(input_width=x.shape[1], input_columns=used.tolist(),
                             target_bytes=targets.tolist(),
                             stored_bytes=fitted.record['model']['parameter_bytes']+2*len(used)+len(targets))
        return ByteModel(fitted, used, targets, x.shape[1])
