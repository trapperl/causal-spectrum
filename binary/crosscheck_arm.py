"""Exploratory 030 -> 028 transfer, separate from the eight scored runs."""
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

import batch_arm as arm
import lift_invariants as lift

HERE = Path(__file__).resolve().parent
H = arm.DT


def load_rule():
    obj = json.loads((HERE/'batch-results'/'family.json').read_text())
    terms = [''.join(t) or '1' for t in lift.TERMS]
    return [{terms.index(t): Fraction(v) for t, v in obj['formula'][key].items()}
            for key in lift.mathlab.BASIS]


def linear(b, c, angle, steps):
    """Same velocity-first integrator, with sin(q) replaced by q."""
    path = np.empty((len(b), steps+1, 2))
    path[:, 0] = angle, 0.
    for j in range(steps):
        q, v = path[:, j].T
        v = v - H*(b*q+c*v)
        path[:, j+1] = np.stack((q+H*v, v), axis=-1)
    return path


def from_rule(rule, path, b):
    # The fitted family uses the state order (velocity, angle).
    q, v = np.moveaxis(path, -1, 0)
    terms = [lift.apply(rule, (-H*float(k), 0., H, 1-H**2*float(k), 0.)) for k in b]
    a, m, d, e, f = np.asarray(terms, float).T[:, :, None]
    return (a*v*v+m*v*q+d*q*q+e*v+f*q)/H


def decay_form(path, b, c):
    """Analytic extension for damped linear motion, derived after the fit."""
    q, v = np.moveaxis(path, -1, 0)
    return (1-H*c[:, None])*v*v + (c-H*b)[:, None]*q*v + b[:, None]*q*q


def max_error(measured, ratio=1.):
    """For each arm, maximum absolute departure in units of its initial value."""
    target = np.asarray(ratio)**np.arange(measured.shape[1])
    return abs(measured/measured[:, :1]-target).max(axis=1)


def audit(base=3650000, n=512, steps=250):
    params = arm.physics(base, n)
    _, b, c = params.T
    undamped = params.copy()
    undamped[:, 2] = 0.
    b_fit = arm.fit(*arm.probe(undamped, base))[:, 1]
    commands = np.zeros((n, steps))
    rule = load_rule()
    results = {}
    for key, angle, damped, nonlinear in [
        ('linear', .1, False, False), ('small', .1, False, True),
        ('large', .9, False, True), ('linear_drag', .1, True, False),
        ('small_drag', .1, True, True)
    ]:
        drag = c if damped else np.zeros_like(c)
        if nonlinear:
            path = arm.simulate(params if damped else undamped, commands, [angle, 0.])
        else:
            path = linear(b, drag, angle, steps)
        q, v = np.moveaxis(path, -1, 0)
        err = {'ordinary': max_error(v*v+b[:, None]*q*q),
               'recovered': max_error(from_rule(rule, path, b))}
        if damped:
            err['decay'] = max_error(decay_form(path, b, c), (1-H*c)[:, None])
        else:
            err['recovered_fitted_b'] = max_error(from_rule(rule, path, b_fit))
        results[key] = {k: {'median': float(np.median(x)), 'max': float(x.max())}
                        for k, x in err.items()}
    return dict(stage='exploratory', base=base, arms=n, steps=steps, dt=H, errors=results)


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
