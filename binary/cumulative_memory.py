"""025. A bounded library that learns from one completed glider at a time.

The online store keeps a prototype for revisions. Deployment only requires
coefficients. No simulator, family IDs, epoch boundaries or exam scores enter.
"""
from copy import deepcopy
import numpy as np

import scientist_model as sm


LIMIT = 4
GRID = sm.GRID


def _unit(y):
    return y/max(1e-10, np.linalg.norm(y))


def _normalize(y):
    return y/max(1e-10, abs(y).max())


def _entry(y, ident, count, tick):
    y = _normalize(y)
    op = sm.compress(y)
    curve = sm.evaluate(op)
    if not np.isfinite(curve).all() or abs(curve).max() > 2:
        raise ValueError('Operator outside supported range')
    return dict(op=op, id=ident, count=count, last=tick, raw=y, curve=curve)


def _audit(indices, readings, audit_id, observed):
    """Use the first four probes for scale and the independent fifth for error."""
    design = sm.DESIGN[indices].reshape(-1, 33)
    target = readings.ravel()-design @ GRID
    test = sm.DESIGN[audit_id]
    residual = observed-test @ GRID

    def error(g):
        x = design @ g
        scale = (x @ target)/(.001+x @ x)
        return np.mean((residual-scale*(test @ g))**2)
    return error, np.mean(residual**2)


class Library:
    def __init__(self):
        self.slots = []
        self.pending = None
        self.tick = self.serial = 0

    def snapshot(self, raw=False, recent=False):
        """References are immutable. Revisions replace whole arrays."""
        slots = self.slots
        if recent and slots:
            slots = [max(slots, key=lambda entry: entry['last'])]
        return tuple(s['raw' if raw else 'curve'] for s in slots)

    def export(self):
        """Portable state for deployment and exact resumption of learning."""
        return dict(format='cumulative-v1', tick=self.tick, serial=self.serial,
                    pending=None if self.pending is None else self.pending.tolist(),
                    slots=[dict(id=s['id'], count=s['count'], last=s['last'],
                                raw=s['raw'].tolist(), op=deepcopy(s['op'])) for s in self.slots])

    def update(self, curve, indices, readings, audit_id, observed):
        """Confirm a new shape on a second example, refresh or evict by recency."""
        if (curve.shape != (33,) or indices.shape != (4,) or readings.shape != (4, 4)
                or observed.shape != (4,) or not np.isfinite(curve).all()
                or not np.isfinite(readings).all() or not np.isfinite(observed).all()
                or indices.dtype.kind not in 'iu' or min(indices) < 0 or max(indices) >= 625
                or not 0 <= audit_id < 625 or audit_id in indices or 624-audit_id in indices):
            raise ValueError('Expected four probes and a separate audit')
        self.tick += 1
        event = dict(t=self.tick, action='skip', id=0, removed=0, op=None)
        shape = curve-GRID
        if np.linalg.norm(shape) < .35:
            return event
        shape = _normalize(shape)
        check, base_error = _audit(indices, readings, audit_id, observed)
        if check(shape) > .25*base_error+.001:
            return event
        similarities = [_unit(shape) @ _unit(s['raw']) for s in self.slots]
        if similarities and max(map(abs, similarities)) >= .92:
            index = int(np.argmax(np.abs(similarities)))
            old = self.slots[index]
            shape *= np.sign(similarities[index])
            # Give a potentially changed response more weight than another
            # near-duplicate. The fifth test can veto either kind of update.
            alpha = .8 if abs(similarities[index]) < .985 else 1/min(8, old['count']+1)
            candidate = _entry((1-alpha)*old['raw']+alpha*shape,
                               old['id'], old['count']+1, self.tick)
            error = check(candidate['curve'])
            if error > min(.25*base_error+.001, check(old['curve'])+.0003):
                self.slots[index] = dict(old, last=self.tick)
                return dict(event, action='retain', id=old['id'])
            self.slots[index] = candidate
            action = 'revise'
        else:
            if self.pending is None or abs(_unit(self.pending) @ _unit(shape)) < .94:
                self.pending = shape
                return event
            shape *= np.sign(self.pending @ shape)
            candidate = _entry(self.pending+shape, self.serial+1, 2, self.tick)
            if check(candidate['curve']) > .25*base_error+.001:
                self.pending = shape
                return event
            self.pending = None
            self.serial += 1
            action = 'add'
            if len(self.slots) == LIMIT:
                stale = min(range(LIMIT), key=lambda i: self.slots[i]['last'])
                event['removed'] = self.slots.pop(stale)['id']
                action = 'evict'
            self.slots.append(candidate)
        return dict(event, action=action, id=candidate['id'],
                    op=dict(deepcopy(candidate['op']), id=candidate['id']))


def restore(obj):
    """Reconstruct state from numbers, without evaluating expression strings."""
    def shape(values):
        a = np.asarray(values, float).copy()
        if a.shape != (33,) or not np.isfinite(a).all() or abs(a).max() > 1.00001:
            raise ValueError('Invalid prototype')
        return a
    def count(value, low, high):
        if type(value) is not int or not low <= value <= high:
            raise ValueError('Invalid clock')
        return value
    if (not isinstance(obj, dict) or obj.get('format') != 'cumulative-v1'
            or not isinstance(obj.get('slots'), list) or len(obj['slots']) > LIMIT):
        raise ValueError('Invalid library')
    lib = Library()
    lib.tick = count(obj['tick'], 0, 2**53)
    lib.serial = count(obj['serial'], 0, lib.tick)
    lib.pending = None if obj['pending'] is None else shape(obj['pending'])
    for row in obj['slots']:
        curve = sm.evaluate(row['op'])
        ident = count(row['id'], 1, lib.serial)
        if abs(curve).max() > 2 or any(s['id'] == ident for s in lib.slots):
            raise ValueError('Invalid operator')
        lib.slots.append(dict(id=ident, count=count(row['count'], 2, lib.tick),
                              last=count(row['last'], 1, lib.tick), raw=shape(row['raw']),
                              op=deepcopy(row['op']), curve=curve))
    return lib


def predict(operators, trials, readings, *, pairs=True):
    """Compute the winning response for matched probe records without planning.

    The same Gaussian likelihood as Scientist.update, sharing one covariance
    solve across worlds with identical inputs. No further probes are needed.
    """
    names, prior = sm.hypotheses(operators)
    if not pairs:
        names, prior = names[:3+len(operators)], prior[:3+len(operators)]
    x = sm.DESIGN[trials].reshape(-1, 33)
    y = readings.reshape(len(readings), -1)-x @ GRID
    noise = np.kron(np.eye(len(trials)), np.eye(4)+np.ones((4, 4)))*.018**2
    cross = x @ prior
    system = cross @ x.T + noise
    solved = np.linalg.solve(system, np.broadcast_to(y.T, (len(names), *y.T.shape)))
    costs = (solved*y.T).sum(axis=1)+np.linalg.slogdet(system)[1][:, None]
    winner = costs.argmin(axis=0)
    w = solved[winner, :, np.arange(len(y))]
    mean = np.einsum('nt,ntj->nj', w, cross[winner])
    return np.clip(GRID+mean, -3., 3.), [names[i] for i in winner]
