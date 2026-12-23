"""067. Fit additive integer transition rules and run them without a training bank."""
from dataclasses import dataclass

import numpy as np


FORMAT = '067-additive-q-r-v-w-80ms'
SWEEPS = 8
SHRINK = 16


def _check(x):
    if (x.ndim != 2 or x.shape[1] != 16 or not len(x) or x.dtype.kind != 'i'
            or (x < -(2**31)).any() or (x > 2**31-1).any()):
        raise ValueError('Expected four complete signed int32-range sensor snapshots')


def _rounded(total, count):
    """Nearest integer, with exact halves rounded away from zero."""
    return np.sign(total)*((np.abs(total)+count//2)//count)


def _keys(x, thresholds):
    return (x[:, -len(thresholds):, None] >= thresholds).sum(axis=2, dtype=np.int64)


def _array(data, shape, dtype):
    a = np.asarray(data)
    limits = np.iinfo(dtype)
    if (a.shape != shape or a.dtype.kind != 'i'
            or (a < limits.min).any() or (a > limits.max).any()):
        raise ValueError('Invalid integer rule table')
    return a.astype(dtype)


@dataclass(frozen=True)
class Program:
    thresholds: np.ndarray
    tables: np.ndarray
    push: np.ndarray

    def step(self, x, action, *, ignore_action=False):
        """One direct table entry per coordinate and one command offset."""
        _check(x)
        if (action.shape != (len(x),) or action.dtype.kind not in 'iu'
                or (action < 0).any() or (action > 1).any()):
            raise ValueError('Each command must be 0 or 1')
        keys = _keys(x, self.thresholds)
        offsets = self.tables[np.arange(len(self.tables)), keys].sum(1, dtype=np.int64)
        command = (_rounded(self.push.sum(0, dtype=np.int64), 2)
                   if ignore_action else self.push[action])
        return x[:, -4:].astype(np.int64) + offsets + command

    def rollout(self, query, actions, *, ignore_action=False):
        _check(query)
        if actions.ndim != 2 or len(actions) != len(query) or actions.shape[1] < 1:
            raise ValueError('Expected one command sequence per history')
        history = query.astype(np.int64)
        path = np.empty((*actions.shape, 4), np.int64)
        for i, action in enumerate(actions.T):
            path[:, i] = self.step(history, action, ignore_action=ignore_action)
            history = np.concatenate((history[:, 4:], path[:, i]), axis=1)
        return path

    def export(self):
        return dict(format=FORMAT, thresholds=self.thresholds.tolist(),
                    tables=self.tables.tolist(), push=self.push.tolist())

    @classmethod
    def restore(cls, obj):
        if (not isinstance(obj, dict) or set(obj) != {'format', 'thresholds', 'tables', 'push'}
                or obj['format'] != FORMAT):
            raise ValueError('Unknown integer program')
        shape = np.shape(obj['thresholds'])
        if shape not in ((16, 7), (4, 7), (16, 31), (4, 31)):
            raise ValueError('Unexpected coordinate or threshold count')
        thresholds = _array(obj['thresholds'], shape, np.int32)
        if (thresholds[:, 1:] < thresholds[:, :-1]).any():
            raise ValueError('Thresholds out of order')
        tables = _array(obj['tables'], (shape[0], shape[1]+1, 4), np.int16)
        return cls(thresholds, tables, _array(obj['push'], (2, 4), np.int16))


def fit(x, delta, *, bins=8, current=False):
    """Integer backfitting. Each coordinate sees the residual of all other terms."""
    _check(x)
    n = len(x)
    if (type(bins) is not int or bins not in (8, 32) or type(current) is not bool
            or n % 2 or n < 2*bins or delta.shape != (n, 4) or delta.dtype.kind != 'i'
            or (delta < -32768).any() or (delta > 32767).any()):
        raise ValueError('Expected balanced actions and signed int16-range changes')
    width = 4 if current else 16
    indices = np.arange(1, bins)*n//bins
    thresholds = np.sort(x[:, -width:], axis=0)[indices].T.astype(np.int32)
    keys = _keys(x, thresholds)
    counts = [np.bincount(k, minlength=bins)[:, None] for k in keys.T]
    push = np.zeros((2, 4), np.int64)
    tables = np.zeros((width, bins, 4), np.int64)
    residual = delta.astype(np.int64, order='C')
    # The first half of the rows received left pushes, the second half right.
    halves = residual.reshape(2, n//2, 4)
    for _ in range(SWEEPS):
        halves += push[:, None]
        push = _rounded(halves.sum(1), n//2)
        halves -= push[:, None]
        for j in reversed(range(width)):
            k = keys[:, j]
            residual += tables[j, k]
            totals = np.zeros((bins, 4), np.int64)
            np.add.at(totals, k, residual)
            tables[j] = _rounded(totals, counts[j]+SHRINK)
            residual -= tables[j, k]
    return Program(thresholds, _array(tables, tables.shape, np.int16),
                   _array(push, push.shape, np.int16))
