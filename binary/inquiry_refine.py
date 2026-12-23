"""Test a learned rational response of a selected factor on fresh observations."""
import numpy as np

import glide_model as gm
import glide_vision as vision
from inquiry_math import _basis, _regression


def _lift(x, j, c):
    # Replace just one scalar feature by a small rational basis.
    y = x.copy()
    z = x[:, 9+j]
    y[:, 9+j] = z/(1+c*z*z)
    return np.column_stack((y, z*z*y[:, 9+j]))


def fit(model, frames, commands):
    """Try a common denominator and two free vector numerators on any selected term."""
    xy, seen = vision.encode(model['detector'], frames)
    v = gm.wrap(xy[:, 1:]-xy[:, :-1])
    ok = seen[:, 2:] & seen[:, 1:-1] & seen[:, :-2] & (abs(v[:, 1:]).max(2) < 5.93)
    base = gm._inputs(xy[:, 1:-1], v[:, :-1], commands[:, 1:])
    out = []
    for code, z, p, target, good in zip(model['code'], base, model['weights'], v[:, 1:], ok):
        x = np.column_stack((z, _basis(z, code)))[good]
        y = target[good]
        cut = 3*len(x)//4
        def loss(matrix, count):
            weights = _regression(matrix[:count], y[:count], .001)
            return np.mean((matrix[count:] @ weights-y[count:])**2)
        # Structure was already screened on the tail in the sparse stage.
        # Evaluate compression only on a wholly independent panel afterwards.
        best = loss(x, cut)
        entry = dict(index=-1, denominator=0., weights=np.vstack((p, [0., 0.])).tolist())
        trials = []
        for j in np.flatnonzero((code[:, :2] != 0).any(1)):
            for c in (0., *np.geomspace(.0625, 32., 37)):
                a = _lift(x, j, c)
                trials.append((loss(a, cut), int(j), float(c)))
        if trials:
            error, j, c = min(trials)
            if error < best*.65 and best-error > .00025:
                weights = _regression(_lift(x, j, c), y, .001)
                entry = dict(index=j, denominator=c, weights=weights.tolist())
        out.append(entry)
    return out


def move(model, fits, p, v, a):
    """Rational variant, including the unchanged sparse predictor where rejected."""
    z = gm._inputs(p, v, a)
    result = np.empty_like(v, float)
    for i, (entry, code) in enumerate(zip(fits, model['code'])):
        x = z[i].reshape(-1, 9)
        x = np.column_stack((x, _basis(x, code)))
        if entry['index'] >= 0:
            x = _lift(x, entry['index'], entry['denominator'])
        else:
            x = np.column_stack((x, np.zeros(len(x))))
        result[i] = (x @ np.asarray(entry['weights'])).reshape(v[i].shape)
    result = result.clip(-6., 6.)
    return (p+result) % 32., result
