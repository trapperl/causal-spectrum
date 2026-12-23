"""Read-only motor adapter for a frozen 026 library. Requires NumPy.

    adapter = MotorAdapter(model)
    commands = adapter.probes[0]                 # four pushes from rest
    y = adapter.observe(blank, frames)          # (batch, 4)
    decision = adapter.predict(y[:, None, :])  # one or two trials
    pushes = adapter.steer(decision['curve'], targets)

A caller must reset velocity and the command filter before each trial.
Build a new adapter after changing the library.
"""
from itertools import combinations

import numpy as np

import archive_memory as memory
import scientist_model as sm
import scientist_plan as plan


def _inverse(system):
    return np.linalg.inv(system), np.linalg.slogdet(system)[1]


def _cost(y, inverse, logdet):
    products = (y[:, :, None]*y[:, None, :]).reshape(len(y), -1)
    return products @ inverse.reshape(len(inverse), -1).T + logdet


class _Trial:
    """Cache Gaussian gains and observation covariances for one probe prefix."""

    def __init__(self, bank, saved, k):
        x = sm.DESIGN[list(memory.TRIALS[:k])].reshape(-1, 33)
        noise = np.kron(np.eye(k), memory.NOISE)
        self.baseline = x @ sm.GRID
        priors = list(sm.hypotheses()[1])
        for width in (1, 2):
            for subset in combinations(bank, width):
                v = np.stack(subset)
                priors.append(memory.SCALE**2*(v.T @ v))
        cross = x @ np.stack(priors)
        self.cost = _inverse(cross @ x.T + noise)
        self.gain = self.cost[0] @ cross
        if saved:
            self.projected = np.stack([x @ sm.evaluate(s['op']) for s in saved])
            z = self.projected
            self.old_cost = _inverse(noise + memory.SCALE**2*z[:, :, None]*z[:, None, :])
            self.precision = np.linalg.inv(noise)
            w = z @ self.precision
            self.amplitude = w / ((w*z).sum(1, keepdims=True)+memory.SCALE**-2)
            self.cutoff = 9.35 if k == 1 else 16.

    def current(self, y):
        costs = _cost(y, *self.cost)
        j = costs.argmin(1)
        mu = np.einsum('ni,nij->nj', y, self.gain[j])
        return np.clip(sm.GRID+mu, -3., 3.), costs[np.arange(len(j)), j]


class MotorAdapter:
    """Choose gate, active or wide. Training, images and simulator labels are absent."""

    probes = (plan.ACTIONS[list(memory.TRIALS)]-2)/2
    observe = staticmethod(sm.observe)

    def __init__(self, model, policy='gate'):
        if policy not in ('gate', 'active', 'wide'):
            raise ValueError('Unknown policy')
        store = memory.Archive.restore(model)
        bank = store.live.snapshot()
        if policy == 'wide':
            bank += tuple(sm.evaluate(s['op']) for s in store.saved)
        self.saved = store.saved if policy == 'gate' else []
        self.trials = [_Trial(bank, self.saved, k) for k in (1, 2)]
        self.ids = np.array([s['id'] for s in self.saved], int)

    def predict(self, readings):
        """Accept 1 or 2 noisy camera displacement records for each batch row."""
        a = np.asarray(readings, float)
        if (a.ndim != 3 or a.shape[1:] not in ((1, 4), (2, 4))
                or not len(a) or not np.isfinite(a).all()):
            raise ValueError('Expected a batch of one or two trials')
        t = self.trials[a.shape[1]-1]
        y = a.reshape(len(a), -1)-t.baseline
        curve, best = t.current(y)
        if not self.saved:
            return dict(curve=curve, candidate=np.zeros(len(a), int), accepted=np.zeros(len(a), bool))
        first = _cost(y[:, :4], *self.trials[0].old_cost)
        pick = first.argmin(1)
        costs = first if a.shape[1] == 1 else _cost(y, *t.old_cost)
        old = costs[np.arange(len(a)), pick]
        scale = (y*t.amplitude[pick]).sum(1)
        err = y-scale[:, None]*t.projected[pick]
        lack = ((err @ t.precision)*err).sum(1)
        accepted = (best-old >= 2*np.log(4.)) & (lack <= t.cutoff)
        for i in np.unique(pick[accepted]):
            rows = (pick == i) & accepted
            op = sm.evaluate(self.saved[i]['op'])
            curve[rows] = np.clip(sm.GRID+scale[rows, None]*op, -3., 3.)
        return dict(curve=curve, candidate=self.ids[pick], accepted=accepted)

    @staticmethod
    def steer(curves, targets):
        """Return signed commands. Units are pixels of horizontal displacement."""
        idx = plan.goals(curves, targets).argmin(1)
        return (plan.ACTIONS[idx]-2)/2
