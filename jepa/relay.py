"""Delayed interactions with the original four-switch parameter budget."""
from itertools import combinations

import numpy as np

from .model import DIM, JEPA, alignment, norm_backward, normalize
from .world import BASE, OFFSETS, STATES, nuisance, render

ARCHITECTURES = ('recurrent', 'gated')
PAIRS = np.array(list(combinations(range(4), 2)))
# Each pair has two other possible displays. Reserve one, including both orders.
RESERVED = (2, 3, 1, 0, 2, 1)
TRAIN_PATHS = np.array([(a, b, k) for (i, j), skip in zip(PAIRS, RESERVED)
                        for a, b in ((i, j), (j, i)) for k in range(4) if k != skip])
TEST_PATHS = np.array([(a, b, k) for (i, j), k in zip(PAIRS, RESERVED)
                       for a, b in ((i, j), (j, i))])
MATCHED_PATHS = np.array([p for p in TRAIN_PATHS if len(set(p)) == 3])


def outcomes(signs, paths):
    """The register changes twice without visible feedback. Only k lights up."""
    latch = signs[:, paths[:, 0]]
    comparison = latch * signs[:, paths[:, 1]]
    return comparison


def relay_batch(rng, layouts, batch):
    if batch <= 0 or batch % len(STATES):
        raise ValueError('Use a positive multiple of 16 histories.')
    chosen = layouts[rng.integers(len(layouts), size=batch)]
    texture, timing = nuisance(rng, batch)
    signs = rng.permutation(np.tile(STATES, (batch // len(STATES), 1)))
    history, _ = render(chosen, texture, timing, signs)
    # Select one of six allowed paths per unordered pair, shared across the batch.
    paths = TRAIN_PATHS[np.arange(6)*6 + rng.integers(6, size=6)]
    effect = outcomes(signs, paths)
    lamp = BASE + 16 * (chosen // 4) + chosen % 4
    index = lamp[:, paths[:, 2], None] + OFFSETS
    future = np.repeat(history[:, -1:, :], len(paths), axis=1)
    future[np.arange(batch)[:, None, None], np.arange(len(paths))[None, :, None],
           index] += effect[:, :, None]
    return history, future, paths


def _transpose(x):
    return np.swapaxes(x, -1, -2)


def _accumulate(dest, indices, delta):
    # Paths may repeat an action. Sum contributions before each update.
    for idx, value in zip(indices, delta):
        dest[idx] += value


class Relay(JEPA):
    """Three latent actions without teacher forcing, extra weights or input labels."""

    def rollout(self, z, paths, architecture):
        p = self.params
        if architecture == 'recurrent':
            x = np.broadcast_to(z, (len(paths), *z.shape))
            cache = []
            for a in paths.T:
                h = np.tanh(x @ p['u'][a] + p['d'][a])
                pred, length = normalize(h @ p['q'][a] + p['e'][a])
                cache.append((a, x, h, pred, length))
                x = pred
        elif architecture == 'gated':
            # Reuse the same addressing weights for both reads. The latch
            # and current read interact before the final display projection.
            i, j, k = paths.T
            reads = np.tanh(z @ p['u'] + p['d'])
            h = np.sqrt(np.float32(DIM)) * reads[i] * reads[j]
            pred, length = normalize(h @ p['q'][k] + p['e'][k])
            cache = (reads, h, pred, length)
        else:
            raise ValueError(architecture)
        return _transpose12(pred), cache

    def head_grad(self, z, target, paths, architecture):
        """Return prediction loss, head gradients and the gradient at the encoder."""
        p = self.params
        pred, cache = self.rollout(z, paths, architecture)
        diff = pred - target
        n = len(z) * len(paths)
        loss = np.sum(diff * diff) / n
        dy = _transpose12(diff) * (2.0 / n)
        grad = {k: np.zeros_like(p[k]) for k in ('u', 'd', 'q', 'e')}
        if architecture == 'recurrent':
            for a, prev, inner, out, length in reversed(cache):
                ds = norm_backward(dy, out, length)
                _accumulate(grad['q'], a, _transpose(inner) @ ds)
                _accumulate(grad['e'], a, ds.sum(1, keepdims=True))
                dt = (ds @ _transpose(p['q'][a])) * (1 - inner * inner)
                _accumulate(grad['u'], a, _transpose(prev) @ dt)
                _accumulate(grad['d'], a, dt.sum(1, keepdims=True))
                dy = dt @ _transpose(p['u'][a])
            dz = dy.sum(0)
        else:
            i, j, k = paths.T
            reads, gates, out, length = cache
            ds = norm_backward(dy, out, length)
            _accumulate(grad['q'], k, _transpose(gates) @ ds)
            _accumulate(grad['e'], k, ds.sum(1, keepdims=True))
            dg = (ds @ _transpose(p['q'][k])) * np.sqrt(np.float32(DIM))
            dr = np.zeros_like(reads)
            _accumulate(dr, i, dg * reads[j])
            _accumulate(dr, j, dg * reads[i])
            dt = dr * (1 - reads * reads)
            grad['u'] = z.T @ dt
            grad['d'] = dt.sum(1, keepdims=True)
            dz = (dt @ _transpose(p['u'])).sum(0)
        return float(loss), grad, dz

    def loss_grad(self, history, target, paths, architecture, kernel=None, strength=0.):
        p = self.params
        z, (x, h, lz) = self.encode(history)
        loss, grad, dz = self.head_grad(z, target, paths, architecture)
        aux = 0.
        if kernel is not None:
            aux, da = alignment(z, kernel)
            dz += strength * da
        dr = norm_backward(dz, z, lz)
        dh = (dr @ p['v'].T) * (1 - h * h)
        grad.update(v=h.T @ dr, c=dr.sum(0), w=x.T @ dh, b=dh.sum(0))
        return float(loss), float(aux), grad


def _transpose12(x):
    """Swap the path and batch axes."""
    return np.swapaxes(x, 0, 1)
