"""120. Learn a distance for each horizon using only 119's paired trials."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import fast120
import shared_run
import timescales119 as previous


ROOT = Path(__file__).resolve().parents[1]/'results'
TRAIN = ROOT/'119-counter'
MODEL = ROOT/'120-horizons/weights.json'
SCALES = (1, 4, 12)
KNOTS = (2, 4, 8, 16, 24, 32)
SOURCE = 'a98ff950be4730d5e8efa690ac2471bb09e64abebe317b76a94a8c49386e1c5c'


def _training_world(seed, w, saved, graph):
    """Match the prior measured interventions, including all hidden commands."""
    s = previous.study
    src, law, field = s._setting(seed, w['group'])
    calibration = s._calibrate(seed, w['group'], graph, src, law, field)
    maps = s._models(graph, calibration, lambda b, x: s.world.step(x, field, law[b]))[0]
    routes = maps['safe']
    if sha256(routes.astype('<i4').tobytes()).hexdigest() != w['scores']['safe']['routes']:
        raise ValueError('Different inferred routes in training')
    start = s.patches._scenes(seed, 119103, 1)[0]
    children = np.stack([s.design.predict(graph, start, routes[b], b) for b in (0, 1)])
    flow = fast120.Flow(routes, start)
    expectation = np.stack([flow.project(children, h-1) for h in KNOTS])
    suffix = np.random.default_rng([seed, 119104]).integers(2, size=(previous.PAIRS, 63))
    measured = previous._outcomes(start, law, field, suffix)
    if saved['seed'] != seed or sha256(measured.tobytes()).hexdigest() != saved['outcomes']:
        raise ValueError('Different training endpoints')
    take = [previous.HORIZONS.index(h) for h in KNOTS]
    goals = measured[take] == 1
    losses, margins = [], []
    for j, side in enumerate(SCALES):
        pred = previous._pool(expectation, side)[:, :, None]
        y = previous._pool(goals, side)
        loss = ((pred-y)**2).mean((-1, -2))
        other = ((pred[:, ::-1]-y)**2).mean((-1, -2))
        ref = np.array(saved['scores'][j]['mse'])[take]
        np.testing.assert_allclose(loss.mean((1, 2)), ref, rtol=0, atol=1e-13)
        losses.append(loss)
        margins.append(other-loss)
    # [horizon, intervention, suffix, spatial scale]
    return np.stack(losses, -1), np.stack(margins, -1)


def _fit(noise, gaps):
    """Nonnegative ridge regression on the advantage of the right command.

    First express each scale's errors in units of its mean forecast error.
    Fit a unit margin on both directions of every paired intervention.
    Only three features, so checking the faces of the orthant is cheap.
    """
    if np.any(noise <= 0) or not np.isfinite(gaps).all():
        raise ValueError('Expected positive forecast errors and finite margins')
    z = gaps/noise
    g = z.T @ z / len(z)
    ridge = max(1e-12, float(np.trace(g))/300)
    a = g+ridge*np.eye(len(noise))
    mean = z.mean(0)
    best = np.zeros_like(noise)
    cost = 0.
    for count in range(1, len(noise)+1):
        for active in combinations(range(len(noise)), count):
            use = list(active)
            w = np.zeros_like(noise)
            w[use] = np.linalg.solve(a[np.ix_(use, use)], mean[use])
            if min(w) < 0:
                continue
            value = w @ a @ w - 2*w @ mean
            if value < cost:
                cost, best = value, w
    if best.sum() == 0:
        best[0] = 1.
    return best/best.sum(), ridge


def fit():
    from scope_design import frozen
    r = json.loads((TRAIN/'summary.json').read_bytes())['result']
    raw = (TRAIN/'timescales.json').read_bytes()
    curves = json.loads(raw)
    if shared_run.digest(r) != SOURCE or curves['source'] != SOURCE or r['pilot']:
        raise ValueError('Expected official 119 training worlds')
    graph = frozen()
    pairs = [_training_world(r['seed']+i, w, saved, graph) for i, (w, saved) in enumerate(
             zip(r['worlds'], curves['worlds'], strict=True))]
    loss, gap = [np.stack(col, axis=1).reshape(len(KNOTS), -1, len(SCALES))
                 for col in zip(*pairs, strict=True)]
    rows = []
    for h, scores, differences in zip(KNOTS, loss, gap, strict=True):
        noise = scores.mean(0)
        weights, ridge = _fit(noise, differences)
        rows.append(dict(h=h, mse=noise.tolist(), weight=weights.tolist(), ridge=ridge,
                         accuracy=(differences > 0).mean(0).tolist(),
                         fitted_accuracy=float(((differences/noise)@weights > 0).mean())))
    return dict(training=SOURCE, observations=sha256(raw).hexdigest(),
                worlds=len(pairs), trials_per_horizon=loss.shape[1],
                scales=list(SCALES), rows=rows)


def coefficients(model, horizon):
    """Distance multipliers for the equal and fitted scale mixtures."""
    if horizon < 2 or horizon > 32:
        raise ValueError('Expected a first action and at least one future action')
    rows = model['rows']
    def interpolate(key):
        return np.array([np.interp(horizon, KNOTS, [r[key][i] for r in rows])
                         for i in range(len(SCALES))])
    precision = 1/interpolate('mse')
    return precision/3, precision*interpolate('weight')


if __name__ == '__main__':
    print(json.dumps(fit(), sort_keys=True, allow_nan=False, indent=2))
