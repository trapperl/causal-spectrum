"""Unsupervised grouping of changes, fitted only on ordinary training outcomes."""
from dataclasses import dataclass

import numpy as np

from .train import BATCH
from .world import split_layouts, train_batch

CALIBRATION_BATCHES = 8


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def graph_partition(samples):
    """Unit eigenmodes of normalized adjacency span the components.

    Entries of the projector on that subspace are positive exactly within
    components. This construction is invariant to a basis rotation.
    """
    x = np.unique(np.asarray(samples, dtype=np.float64), axis=0)
    if len(x) == 0 or (np.linalg.norm(x, axis=1) < 1e-10).any():
        raise ValueError('Need nonzero observed changes')
    x = unit(x)
    affinity = x @ x.T
    affinity[affinity < 1e-8] = 0.
    scale = 1. / np.sqrt(affinity.sum(axis=1))
    values, vectors = np.linalg.eigh(scale[:, None] * affinity * scale[None, :])
    basis = vectors[:, values > 1. - 1e-8]
    links = basis @ basis.T > 1e-8
    _, member = np.unique(links, axis=0, return_inverse=True)
    if len(set(member.tolist())) != basis.shape[1]:
        raise ValueError('Numerically ambiguous connected components')
    prototypes = unit(np.stack([x[member == i].mean(axis=0) for i in range(basis.shape[1])]))
    return prototypes, values


@dataclass
class Groups:
    # The two codes are arbitrary. The losses depend only on co-membership.
    weights: np.ndarray
    bias: np.ndarray
    info: list

    def assign(self, changes, displays):
        projections = np.einsum('npd,pd->np', unit(changes), self.weights[displays])
        return np.where(projections >= self.bias[displays], 1., -1.).astype(np.float32)

    def save(self, filename):
        np.savez(filename, weights=self.weights, bias=self.bias)


def fit_graph(changes):
    weights, info = [], []
    for x in changes.swapaxes(0, 1):
        prototypes, eigen = graph_partition(x)
        k = len(prototypes)
        if k != 2:
            raise ValueError(f'Discovered {k} groups. The selector loss requires two.')
        weights.append(prototypes[1] - prototypes[0])
        info.append(dict(distinct=len(eigen), groups=k,
                         next_eigenvalue=float(eigen[-k-1]) if len(eigen) > k else None))
    return Groups(np.stack(weights), np.zeros(len(weights)), info)


def fit_latent(changes):
    weights, offsets, info = [], [], []
    for d in changes.swapaxes(0, 1):
        x = unit(d.astype(np.float64))
        center = x.mean(axis=0)
        values, vectors = np.linalg.eigh((x - center).T @ (x - center))
        if values[-1] <= 1e-12:
            raise ValueError('Collapsed features')
        weights.append(vectors[:, -1])
        offsets.append(center @ vectors[:, -1])
        info.append(dict(leading_fraction=float(values[-1] / values.sum())))
    return Groups(np.stack(weights), np.array(offsets), info)


def calibration(seed):
    rng = np.random.default_rng(seed + 10000)
    layouts = split_layouts()['train']
    batches = [train_batch(rng, layouts, BATCH) for _ in range(CALIBRATION_BATCHES)]
    return tuple(np.concatenate(parts) for parts in zip(*batches))


def hidden(teacher, images):
    """The teacher's first activation, before the final 64-dimensional map."""
    p = teacher.teacher
    width = p['w'].shape[-1]
    w = p['w'].reshape(4, 256, width).sum(axis=0)
    h = np.tanh(images.reshape(-1, 256) @ w + p['b'])
    return h.reshape(*images.shape[:-1], width)


def differences(x, future, teacher=None, method='graph'):
    rest = x[:, -1:]
    if method == 'graph':
        return future - rest
    if method == 'hidden':
        return hidden(teacher, future) - hidden(teacher, rest)
    if method == 'latent':
        return teacher.targets(future) - teacher.targets(rest)
    raise ValueError(method)


def infer(seed, teacher):
    x, y = calibration(seed)
    return dict(graph=fit_graph(differences(x, y)),
                latent=fit_latent(differences(x, y, teacher, 'latent')),
                hidden=fit_latent(differences(x, y, teacher, 'hidden')))
