"""066. Predict the next four sensor integers and feed them back every 80 ms."""
from dataclasses import dataclass

import numpy as np

from direct_memory import distance
import travel_memory as travel


FORMAT = '066-delta-q-r-v-w-80ms'


def _history(query):
    if (query.ndim != 2 or query.shape[1] != 16 or not len(query)
            or query.dtype.kind != 'i'):
        raise ValueError('Expected four complete signed sensor readings per history')
    return query.astype(np.int64, copy=False)


def _advance(last, delta):
    result = last + delta
    if ((result < last) != (delta < 0)).any():
        raise OverflowError('Predicted sensor reading outside int64')
    return result


@dataclass(frozen=True)
class Memory:
    bank: travel.Memory

    def branches(self, query, rank=None):
        """Return one change vector per body and push, in q, r, v, w order."""
        cost = distance(self.bank, _history(query), rank)
        # The two label rows hold angles and rates. Move the push axis before both.
        pair = travel.vote(cost, self.bank.labels)
        return pair.swapaxes(1, 2).reshape(len(query), 2, 4)

    def rollout(self, query, actions, rank=None, *, pooled=False):
        """Predict absolute states using the initial observations and the action plan."""
        return self._path(query, actions, rank, pooled, None)

    def forked(self, query, actions, rank=None):
        """Share the first five searches of paired plans with identical initial histories."""
        history = _history(query)
        n = len(history)
        if (n % 2 or actions.shape != (n, 8) or actions.dtype.kind not in 'iu'
                or not np.array_equal(history[::2], history[1::2])
                or not np.array_equal(actions[::2, :4], actions[1::2, :4])
                or (actions[::2, 4:] != 0).any() or (actions[1::2, 4:] != 1).any()):
            raise ValueError('Expected paired histories and a left/right fork after four steps')
        common = self.rollout(history[::2], actions[::2, :4], rank)
        # All four slots now hold predictions. One lookup gives both possible changes.
        changes = self.branches(common.reshape(n//2, 16), rank)
        fifth = _advance(common[:, -1:, :], changes).reshape(n, 1, 4)
        first = np.repeat(common, 2, axis=0)
        next_query = np.concatenate((first[:, 1:], fifth), axis=1).reshape(n, 16)
        rest = self.rollout(next_query, actions[:, 5:], rank)
        return np.concatenate((first, fifth, rest), axis=1)

    def refreshed(self, query, actions, actual, rank=None):
        """One-step diagnostic. Each new observation enters only after its forecast."""
        if actual is None or actual.shape != (*actions.shape, 4) or actual.dtype.kind != 'i':
            raise ValueError('Expected four measured integers per body and step')
        return self._path(query, actions, rank, False, actual)

    def _path(self, query, actions, rank, pooled, actual):
        history = _history(query)
        if (actions.ndim != 2 or len(actions) != len(history) or not actions.size
                or actions.dtype.kind not in 'iu' or (actions < 0).any() or (actions > 1).any()):
            raise ValueError('Expected a nonempty plan of 0 or 1 per body')
        rows = np.arange(len(history))
        states = np.empty((*actions.shape, 4), dtype=np.int64)
        for t, push in enumerate(actions.T):
            if pooled:
                cost = distance(self.bank, history, rank)
                delta = travel.nearest(cost, self.bank.labels).reshape(len(rows), 4)
            else:
                delta = self.branches(history, rank)[rows, push]
            last = history[:, -4:]
            states[:, t] = _advance(last, delta)
            if t+1 < actions.shape[1]:
                sample = states[:, t] if actual is None else actual[:, t]
                history = np.concatenate((history[:, 4:], sample), axis=1)
        return states

    def export(self):
        return dict(format=FORMAT, bank=self.bank.export())

    @classmethod
    def restore(cls, obj):
        if (not isinstance(obj, dict) or set(obj) != {'format', 'bank'}
                or obj['format'] != FORMAT):
            raise ValueError('Expected a stored 80 ms transition memory')
        bank = travel.Memory.restore(obj['bank'])
        if bank.thresholds.shape != (16, 7):
            raise ValueError('Expected seven thresholds per reading')
        return cls(bank)


def fit(x, delta):
    """Store one observed change in both angles and both rates for each history."""
    if delta.shape != (len(x), 4):
        raise ValueError('Expected a q, r, v, w change vector per training history')
    return Memory(travel.fit(x, delta.reshape(len(x), 2, 2)))
