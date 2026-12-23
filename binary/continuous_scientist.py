"""024, exploratory test. Freeze two-probe fits and change the commands and horizon.

Run after the main scores have been collected. No fitting to continuous commands.
"""
import json

import numpy as np

import glide_scene as env
import scientist_experiment as ex
import scientist_scene as scene
import scientist_model as sm


def formula(op, z):
    return z*(1-z*z)*np.polynomial.polynomial.polyval(z*z, op['coef'])/(1+op['denom']*z*z)


def interpolate(curves, z):
    return np.stack([np.sign(x)*np.interp(abs(x), sm.GRID, y) for x, y in zip(z, curves)])


def deploy(bot, ops, z):
    """Evaluate the inferred correction continuously. Fall back to interpolation."""
    result = interpolate(bot.curve, z)
    for j, w in enumerate(bot.winner):
        name = bot.names[w]
        if name.startswith('G'):
            selected = [ops[int(k[1:])-1] for k in name.split(' + ')]
            features = np.column_stack([sm.evaluate(op) for op in selected])
            weights = np.linalg.lstsq(features, bot.curve[j]-sm.GRID, rcond=None)[0]
            np.testing.assert_allclose(sm.GRID+features @ weights, bot.curve[j], atol=1e-8)
            result[j] = z[j] + sum(v*formula(op, z[j]) for op, v in zip(selected, weights))
    return result


def train_two(base, w, dark, planner, library):
    student = sm.Scientist(32, library)
    for t in range(2):
        idx = planner.probe(student)
        frames = scene.record(w, ex.plan.ACTIONS[idx], base, 4210+t)
        student.update(idx, sm.observe(dark, frames))
    return student


def block(base):
    planner = ex.Planner(None, False)
    ops, compact, raw, _, _ = ex._sources(base, 32, planner, lambda: None)
    w = scene.worlds(base, 32)
    dark = scene.shutter(w, base, 4200)
    active, cold, table = [train_two(base, w, dark, planner, lib)
                           for lib in (compact, [], raw)]
    # Only after fitting, generate 64 sequences outside the discrete alphabet.
    pulses = env.stream(base, 4600).uniform(-1., 1., (32, 64, 16))
    z = np.empty_like(pulses)
    last = 0.
    for t in range(16):
        last = z[..., t] = (last+pulses[..., t])/2
    fits = dict(formula=deploy(active, ops, z), interpolated=interpolate(active.curve, z),
                cold=interpolate(cold.curve, z), raw=interpolate(table.curve, z))
    true = scene.response(w, z)
    errors = {k: np.abs(np.cumsum(y-true, axis=-1)) for k, y in fits.items()}
    mask = w['kind'] <= 1
    result = {}
    for name, subset in [('related', mask), ('other', ~mask)]:
        for t, r in [(4, .025), (16, .10)]:
            result[f'{name}{t}'] = {k: int((d[subset, :, t-1] <= r).sum())
                                    for k, d in errors.items()}
    return dict(base=base, counts=result)


def run():
    blocks = [block(2600000+i*100) for i in range(16)]
    results = {}
    for metric, arms in blocks[0]['counts'].items():
        n = (24 if metric.startswith('related') else 8)*64
        hits = {k: np.array([row['counts'][metric][k] for row in blocks]) for k in arms}
        paired = {}
        for control in ('interpolated', 'cold', 'raw'):
            delta = (hits['formula']-hits[control])/n
            paired[control] = dict(gain=float(delta.mean()), se=float(delta.std(ddof=1)/4))
        results[metric] = dict(n=16*n, hits={k: int(a.sum()) for k, a in hits.items()}, paired=paired)
    return dict(results=results, blocks=blocks)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
