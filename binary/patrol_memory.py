"""Recall a previously learned motion model from short, image-derived transitions.

Each world has a protected discovery slot and a circular queue of three other
fits. A slot identifies stored coefficients only. Matching uses observed motion,
command coverage and the estimated noise scale, without any change labels.
"""
from operator import index

import numpy as np


SLOTS = 4
FORMAT = 'patrol-memory-v1'
DUPLICATE = .02


def _models(value):
    w = np.asarray(value)
    if (w.ndim != 3 or w.shape[1:] != (9, 2) or len(w) == 0 or w.dtype.kind not in 'fiu'
            or not np.isfinite(w).all() or w.min() < -16 or w.max() > 16):
        raise ValueError('Expected finite motion weights of shape (worlds, 9, 2)')
    return w.astype(float, copy=False)


class Bank:
    """Store and retrieve batched 012 motion weights independently in each world."""

    def __init__(self, old):
        old = _models(old)
        self.weights = np.zeros((len(old), SLOTS, 9, 2))
        self.weights[:, 0] = old
        self._used = np.zeros((len(old), SLOTS), bool)
        self._used[:, 0] = True
        self._next = np.ones(len(old), int)

    def save(self, weights, mask):
        """Return slots written, using -1 for masked worlds and near-duplicates."""
        w = _models(weights)
        mask = np.asarray(mask)
        n = len(self.weights)
        if len(w) != n or mask.shape != (n,) or mask.dtype != np.bool_:
            raise ValueError('Expected one selection flag and model per world')
        difference = np.abs(self.weights-w[:, None]).max(axis=(2, 3))
        duplicate = (self._used & (difference <= DUPLICATE)).any(axis=1)
        rows = np.flatnonzero(mask & ~duplicate)
        slots = self._next[rows]
        self.weights[rows, slots] = w[rows]
        self._used[rows, slots] = True
        self._next[rows] = 1 + slots % (SLOTS-1)
        written = np.full(n, -1, int)
        written[rows] = slots
        return written

    def match(self, current, x, y, valid, sigma):
        """Return a slot per world, or -1 when recall is unsupported.

        x holds the nine glide_model._inputs features per transition. y is the
        observed wrapped velocity from the next frame. valid marks usable rows
        in the diagnostic window. sigma gives the per-world noise scale.
        """
        n = len(self.weights)
        w = _models(current)
        x, y = np.asarray(x, float), np.asarray(y, float)
        valid, sigma = np.asarray(valid), np.asarray(sigma, float)
        if (len(w) != n or valid.ndim != 2 or valid.shape[0] != n or valid.dtype != np.bool_
                or x.shape != (*valid.shape, 9) or y.shape != (*valid.shape, 2)
                or sigma.shape != (n,) or not np.isfinite(sigma).all() or (sigma <= 0).any()):
            raise ValueError('Expected aligned transitions, Boolean validity and positive scales')
        x = np.where(valid[..., None], x, 0.)
        y = np.where(valid[..., None], y, 0.)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('A valid observation contains nonfinite values')

        # Coasts inform the passive dynamics but cannot establish either motor.
        counts = valid.sum(axis=1)
        both = (np.abs(x[..., 3:5]) > .5).any(axis=1).all(axis=1)
        accept = (counts >= 3) & both
        if not accept.any():
            return np.full(n, -1, int)

        # Batch all five forward models together. Include the live fit as a
        # competitor even if it was never saved. Ignore unfilled slots.
        candidates = np.concatenate((self.weights, w[:, None]), axis=1)
        predicted = np.clip(x[:, None] @ candidates, -6., 6.)
        errors = ((predicted-y[:, None])**2).sum(axis=3)
        losses = errors.sum(axis=2)
        losses[:, :SLOTS] = np.where(self._used, losses[:, :SLOTS], np.inf)
        best = losses[:, :SLOTS].argmin(axis=1)
        rows = np.arange(n)
        loss = losses[rows, best]
        losses[rows, best] = np.inf
        # Require both a low absolute error and clear separation. The peak
        # bound prevents one anomalous push from hiding in a long window.
        accept &= loss <= counts * (2.75*sigma)**2
        accept &= errors[rows, best].max(axis=1) <= (5.25*sigma)**2
        accept &= losses.min(axis=1) - loss >= 12*sigma**2
        return np.where(accept, best, -1)

    def export(self, i=0):
        """Save the occupied slots and insertion cursor of one world as JSON data."""
        if isinstance(i, (bool, np.bool_)) or not 0 <= index(i) < len(self.weights):
            raise ValueError('Invalid world index')
        return dict(format=FORMAT, weights=self.weights[i, self._used[i]].tolist(),
                    next=int(self._next[i]))

    @classmethod
    def load(cls, obj):
        """Restore one world, retaining the original eviction order."""
        if (not isinstance(obj, dict) or set(obj) != {'format', 'weights', 'next'}
                or obj['format'] != FORMAT or type(obj['next']) is not int):
            raise ValueError('Invalid motion memory')
        w, cursor = _models(obj['weights']), obj['next']
        if (len(w) > SLOTS or not 1 <= cursor < SLOTS or (len(w) < SLOTS and cursor != len(w))):
            raise ValueError('Invalid motion memory size or insertion cursor')
        for i in range(1, len(w)):
            if (np.abs(w[:i]-w[i]).max(axis=(1, 2)) <= DUPLICATE).any():
                raise ValueError('Duplicate memory entry')
        bank = cls(w[:1])
        bank.weights[0, :len(w)] = w
        bank._used[0, :len(w)] = True
        bank._next[0] = cursor
        return bank
