"""Paired observations and alternatives for separating future embeddings."""
import numpy as np

from .curriculum import batch

METHODS = ('original', 'paired', 'separation', 'context', 'projected', 'mean')
SINGLE = ('original', 'context')
TEMPERATURE = 0.1
WEIGHT = 2.


def paired_batch(seed, index):
    """Both candidates flip. Each queried display then shows its other future."""
    history, future, paths = batch(seed, index)
    other = history.copy()
    regions = other.reshape(len(other), 4, 2, 8, 2, 8)
    branches = paths[0, 1:3]
    if not np.all(np.sort(paths[:, 1:3], axis=1) == np.sort(branches)):
        raise ValueError('Queries must share the candidate pair')
    for j in branches:
        q = regions[:, :, j//2, :, j%2, :]
        q[:, :3] = 2 * q[:, 3:] - q[:, :3]
    reverse = 2 * history[:, -1:] - future
    return np.concatenate((history, other)), np.concatenate((future, reverse)), paths


def separation_loss(pred, target, delta):
    """Squared distance plus a smooth ranking penalty with fixed teacher targets."""
    error = pred - target
    n = pred.shape[0] * pred.shape[1]
    gap = (pred * delta).sum(axis=-1)
    logits = -gap / TEMPERATURE
    penalty = np.logaddexp(0., logits)
    loss = ((error * error).sum() + WEIGHT * TEMPERATURE * penalty.sum()) / n
    sigmoid = np.exp(-np.logaddexp(0., -logits))
    grad = (2. * error - WEIGHT * sigmoid[..., None] * delta) / n
    return float(loss), grad


def context_delta(y, effects):
    """Orient per-query bright vs dim averages using observed training responses."""
    if not np.all(np.abs(effects) == 1):
        raise ValueError('Expected visible binary effects')
    def average(mask):
        count = mask.sum(axis=0)
        if np.any(count == 0):
            raise ValueError('Each query needs both response groups')
        return (y * mask[..., None]).sum(axis=0) / count[:, None].astype(y.dtype)
    contrast = average(effects > 0) - average(effects < 0)
    return effects[..., None] * contrast


class Directions:
    """Estimate display-specific axes from matched training scenes only."""
    def __init__(self, dim):
        self.scatter = np.zeros((4, dim, dim), dtype=np.float64)
        self.sums = np.zeros((4, dim), dtype=np.float64)
        self.counts = np.zeros(4, dtype=int)

    def add(self, delta, effects, paths):
        for j, k in enumerate(paths[:, 3]):
            d = delta[:, j].astype(np.float64)
            self.scatter[k] += d.T @ d
            self.sums[k] += effects[:, j] @ d
            self.counts[k] += len(d)

    def fit(self):
        if np.any(self.counts == 0):
            raise ValueError('No observations for a display')
        values, vectors = np.linalg.eigh(self.scatter)
        if np.any(values[:, -1] <= 0):
            raise ValueError('No visible contrast')
        self.axes = vectors[:, :, -1].astype(np.float32)
        self.means = (self.sums / self.counts[:, None]).astype(np.float32)
        return dict(counts=self.counts.tolist(), explained=(values[:, -1] / values.sum(1)).tolist(),
                    absolute_cosine=(np.abs((self.means * self.axes).sum(1))
                                     / np.linalg.norm(self.means, axis=1)).tolist())

    def direction(self, method, target, effects, paths):
        if method in ('original', 'paired'):
            return None
        if method == 'context':
            return context_delta(target, effects)
        if method == 'mean':
            return effects[..., None] * self.means[paths[:, 3]]
        first, second = np.split(target, 2)
        diff = first - second
        if method == 'projected':
            axis = self.axes[paths[:, 3]]
            diff = (diff * axis).sum(-1, keepdims=True) * axis
        elif method != 'separation':
            raise ValueError(method)
        return np.concatenate((diff, -diff))
