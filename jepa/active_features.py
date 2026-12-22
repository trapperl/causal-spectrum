"""Causal spectral diagnostics for matched observations from a single sensor."""
from dataclasses import dataclass

import numpy as np

from .count_groups import discover
from .stop_policy import agreement, evidence


@dataclass
class State:
    labels: np.ndarray
    modes: np.ndarray
    strength: float


def subspace_drift(a, b):
    """Squared projector distance divided by the sum of the ranks.

    The columns are orthonormal event-space modes. Inner products avoid
    forming either full projector and are invariant to rotations of its basis.
    Two empty subspaces coincide. Exactly one empty subspace gives drift 1.
    """
    if a.shape[0] != b.shape[0]:
        raise ValueError('Consecutive views must have the same events in order')
    ranks = a.shape[1] + b.shape[1]
    if not ranks:
        return 0.
    shared = np.square(a.T @ b).sum()
    return float(np.clip(1. - 2. * shared / ranks, 0., 1.))


def measure(x, previous=None):
    """Return scalar diagnostics and state for the next prefix of this sensor.

    Rows must refer to the same events in order across prefixes. Start each
    sensor with previous=None. Change features are zero at the first prefix.
    Tail is the share of the retained kernel spectrum after the proposed gap.
    Explained is the share of centered feature variance in the retained modes.
    """
    x = np.asarray(x, dtype=np.float64)
    model = discover(x)
    scores = evidence(model, x)
    centered = x - model.mean
    z = centered @ model.basis
    # The projection contains the scaled leading left singular vectors.
    # QR restores orthogonality even when eigenvalues are nearly tied.
    modes = np.linalg.qr(z, mode='reduced')[0]
    state = State(model.predict(x), modes, scores['strength'])
    spectrum = model.eigenvalues
    energy = np.einsum('ij,ij->', centered, centered)
    record = dict(proposed=model.count, rank=modes.shape[1], ratio=model.ratio,
                  tail=float(spectrum[model.count:].sum() / spectrum.sum()),
                  explained=float(np.square(z).sum()/energy) if energy else 0.,
                  ari=0., drift=0., delta=0., **scores)
    if previous is not None:
        record.update(drift=subspace_drift(previous.modes, modes),
                      ari=agreement(previous.labels, state.labels),
                      delta=state.strength - previous.strength)
    return record, state
