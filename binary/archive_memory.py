"""026. Read one archived response from a noisy motor trial, or decline it."""
from copy import deepcopy
from itertools import combinations

import numpy as np

import cumulative_memory as memory
import scientist_model as sm
from scientist_experiment import FIXED


CAPACITY = 4
TRIALS = tuple(FIXED[:2])
SCALE = .42
NOISE = (np.eye(4)+np.ones((4, 4)))*.018**2


def _key(op):
    """Expected four relative displacements per unit gain, minus linear motion."""
    return (sm.DESIGN[TRIALS[0]] @ sm.evaluate(op)).tolist()


class Archive:
    """Four active entries and a FIFO of compressed evictions. Reads never write."""

    def __init__(self):
        self.live = memory.Library()
        self.saved = []

    def update(self, curve, indices, readings, audit_id, observed):
        before = {s['id']: s for s in self.live.slots}
        event = self.live.update(curve, indices, readings, audit_id, observed)
        if event['removed']:
            old = before[event['removed']]
            op = deepcopy(old['op'])
            self.saved.append(dict(id=old['id'], op=op, key=_key(op)))
            del self.saved[:-CAPACITY]
        return event

    def export(self):
        return dict(format='archive-v1', live=self.live.export(), saved=deepcopy(self.saved))

    @classmethod
    def restore(cls, data):
        if (not isinstance(data, dict) or data.get('format') != 'archive-v1'
                or not isinstance(data.get('saved'), list) or len(data['saved']) > CAPACITY):
            raise ValueError('Invalid archive')
        state = cls()
        state.live = memory.restore(data['live'])
        used = {s['id'] for s in state.live.slots}
        for entry in data['saved']:
            ident = entry['id']
            key = np.asarray(entry['key'], float)
            if (type(ident) is not int or not 1 <= ident <= state.live.serial or ident in used
                    or key.shape != (4,) or not np.allclose(key, _key(entry['op']), atol=1e-10, rtol=0)
                    or abs(sm.evaluate(entry['op'])).max() > 2):
                raise ValueError('Invalid archived ID, operator or key')
            used.add(ident)
            state.saved.append(deepcopy(entry))
        return state


def _inference(readings):
    a = np.asarray(readings, float)
    if (a.ndim != 3 or a.shape[1:] not in ((1, 4), (2, 4)) or not len(a)
            or not np.isfinite(a).all()):
        raise ValueError('Expected one or two fixed trials per world')
    steps = a.shape[1]
    x = sm.DESIGN[list(TRIALS[:steps])].reshape(-1, 33)
    residual = a.reshape(len(a), -1)-x @ sm.GRID
    noise = np.kron(np.eye(steps), NOISE)
    return x, residual, noise


def _rank(vectors, residual, noise):
    """Single-shape Gaussian marginal costs. Only the first four key values enter."""
    cov = noise + SCALE**2*vectors[:, :, None]*vectors[:, None, :]
    solved = np.linalg.solve(cov, np.broadcast_to(residual.T, (len(vectors), *residual.T.shape)))
    return (solved*residual.T).sum(1)+np.linalg.slogdet(cov)[1][:, None]


def _fit(bank, data):
    """Same priors and pair rule as 025, optionally expanded to eight slots."""
    x, residual, noise = data
    priors = list(sm.hypotheses()[1])
    for k in (1, 2):
        for subset in combinations(bank, k):
            g = np.stack(subset)
            priors.append(SCALE**2*(g.T @ g))
    cross = x @ np.stack(priors)
    cov = cross @ x.T + noise
    solved = np.linalg.solve(cov, np.broadcast_to(residual.T, (len(cov), *residual.T.shape)))
    costs = (solved*residual.T).sum(1)+np.linalg.slogdet(cov)[1][:, None]
    j = costs.argmin(0)
    rows = np.arange(len(j))
    mean = np.einsum('nt,ntj->nj', solved[j, :, rows], cross[j])
    return np.clip(sm.GRID+mean, -3., 3.), costs[j, rows]


def read(store, readings):
    """Deployable read. No simulator, outcomes, labels, goals or future probes."""
    data = _inference(readings)
    x, y, noise = data
    active, best = _fit(store.live.snapshot(), data)
    n = len(y)
    if not store.saved:
        return dict(gate=active, active=active, forced=active, candidate=np.zeros(n, int),
                    accepted=np.zeros(n, bool))
    keys = np.array([s['key'] for s in store.saved])
    # Lock the shortlist on the first trial even when a second one is present.
    pick = _rank(keys, y[:, :4], NOISE).argmin(0)
    ids = np.array([s['id'] for s in store.saved])[pick]
    forced, accepted = active.copy(), np.zeros(n, bool)
    precision = np.linalg.inv(noise)
    for i in np.unique(pick):
        rows = pick == i
        op = sm.evaluate(store.saved[i]['op'])
        u = x @ op
        w = u @ precision
        scale = (y[rows] @ w)/(w @ u + SCALE**-2)
        forced[rows] = np.clip(sm.GRID + scale[:, None]*op, -3., 3.)
        err = y[rows]-scale[:, None]*u
        lack = ((err @ precision)*err).sum(1)
        cost = _rank(u[None], y[rows], noise)[0]
        # Require a fourfold likelihood advantage and a plausible residual.
        accepted[rows] = ((best[rows]-cost >= 2*np.log(4.))
                          & (lack <= (9.35 if len(x) == 4 else 16.)))
    return dict(gate=np.where(accepted[:, None], forced, active), active=active,
                forced=forced, candidate=ids, accepted=accepted)


def controls(store, readings):
    """Control arms are evaluated separately and never supply the gate."""
    data = _inference(readings)
    wide = store.live.snapshot()+tuple(sm.evaluate(s['op']) for s in store.saved)
    return {a: _fit(bank, data)[0] for a, bank in (
        ('cold', ()), ('recent', store.live.snapshot(recent=True)), ('wide', wide))}
