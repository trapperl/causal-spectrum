"""Evaluate the two exploratory differential equations on new CPU worlds.

No changes to the 021 protocol or original results. The integration table is
fixed before generating new worlds. Only the scorer uses their hidden class.
"""
import json
from pathlib import Path

import numpy as np

from distill_inquiry import GRID, recording, discover, solve
from glide_experiment import _distance
import glide_model as gm
import glide_scene as env
import glide_vision as vision
from inquiry_experiment import _start, FUTURES
import inquiry_math as laws
import inquiry_scene as scene
import inquiry_refine as refine


def lift(x, j, curve):
    # The fitted fractions were odd, so reflect their normalized half-domain.
    z = x[:, 9+j]
    y = x.copy()
    y[:, 9+j] = np.sign(z)*np.interp(abs(z), GRID, curve)
    return y


def fit(model, frames, commands, curve):
    """Try one fixed learned response, with the same validation gate as 021."""
    xy, seen = vision.encode(model['detector'], frames)
    v = gm.wrap(xy[:, 1:]-xy[:, :-1])
    ok = seen[:, 2:] & seen[:, 1:-1] & seen[:, :-2] & (abs(v[:, 1:]).max(2) < 5.93)
    base = gm._inputs(xy[:, 1:-1], v[:, :-1], commands[:, 1:])
    out = []
    for code, z, p, target, good in zip(model['code'], base, model['weights'], v[:, 1:], ok):
        x = np.column_stack((z, laws._basis(z, code)))[good]
        y = target[good]
        cut = 3*len(x)//4
        def loss(a):
            w = laws._regression(a[:cut], y[:cut], .001)
            return np.mean((a[cut:] @ w-y[cut:])**2)
        best = loss(x)
        # A speed multiplier could take the input outside the fitted domain.
        trials = [(loss(lift(x, j, curve)), j) for j, term in enumerate(code)
                  if any(term[:2]) and not term[3]]
        state = (-1, p)
        if trials:
            error, j = min(trials)
            if error < best*.65 and best-error > .00025:
                state = j, laws._regression(lift(x, j, curve), y, .001)
        out.append(state)
    return out


def move(model, states, curve, p, v, a):
    z = gm._inputs(p, v, a)
    result = np.empty_like(v)
    for i, ((j, weights), code) in enumerate(zip(states, model['code'])):
        x = np.column_stack((z[i], laws._basis(z[i], code)))
        if j >= 0:
            x = lift(x, j, curve)
        result[i] = x @ weights
    result = result.clip(-6., 6.)
    return (p+result) % 32., result


def block(base, curves):
    n = 32
    w = scene.world(base, n)
    data = scene.discovery(w, 256)
    model = laws.fit(*data)
    fits = {name: fit(model, *data, curve) for name, curve in curves.items()}
    individual = refine.fit(model, *data)
    p, v, xy, speed, ok = _start(w, model['detector'], FUTURES, 2100)
    paths = {name: (xy, speed) for name in ['sparse', 'rational', *curves]}
    actions = env.stream(base, 2101).integers(5, size=(4, n, FUTURES)).repeat(2, 0)
    for a in actions:
        p, v = scene.step(w, p, v, a)
        paths['sparse'] = laws.move(model, *paths['sparse'], a)
        paths['rational'] = refine.move(model, individual, *paths['rational'], a)
        for name, curve in curves.items():
            paths[name] = move(model, fits[name], curve, *paths[name], a)
    hit = {name: (_distance(state[0], p) <= 1.) & ok for name, state in paths.items()}
    sat = w['kind'] == 1
    return dict(base=base, saturated={k: int(a[sat].sum()) for k, a in hit.items()},
                other={k: int(a[~sat].sum()) for k, a in hit.items()},
                selected={k: [int(sum(sat[i] == group and j >= 0
                                 for i, (j, _) in enumerate(choices))) for group in (True, False)]
                          for k, choices in fits.items()})


def run(rows):
    fits = [r['refinement'] for r in rows[:256] if r['refinement']]
    curves = {name: solve(discover(fits, robust)['terms'])
              for name, robust in [('pooled', False), ('median', True)]}
    blocks = [block(2075000 + 100*i, curves) for i in range(16)]
    result = dict(blocks=blocks)
    for key, n in [('saturated', 64), ('other', 448)]:
        scores = {k: np.array([b[key][k] for b in blocks]) for k in blocks[0][key]}
        result[key] = dict(forecasts=n*16, hits={k: int(a.sum()) for k, a in scores.items()})
        result[key]['median_gains'] = {}
        for name in ('sparse', 'rational', 'pooled'):
            delta = (scores['median']-scores[name])/n
            result[key]['median_gains'][name] = dict(gain=float(delta.mean()),
                                                    se=float(delta.std(ddof=1)/4))
    return result


if __name__ == '__main__':
    print(json.dumps(run(recording(Path(__file__).with_name('inquiry-lab.html'))), indent=2))
