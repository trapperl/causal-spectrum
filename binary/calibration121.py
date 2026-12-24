"""121 development check. Replay only 119's paired trials before choosing a floor."""
from hashlib import sha256
import json

import numpy as np

import fast120
import shared_run
import timescales119 as previous
from weights120 import TRAIN, KNOTS, SOURCE


OBSERVATIONS = '1954f94389ee655032082a0154318181f5ef1186e408c13eeb458986f652c8e0'
FLOORS = (1e-6, 1e-4, 1e-3, 1e-2)
EDGES = (*FLOORS, .05, .10, .25, .5)
BINS = ('p=0', 'p=1', *(f'({lo:g},{hi:g}]' for lo, hi in zip((0., *EDGES), EDGES)))
METRICS = ('brier', 'log_loss', 'ranking_loss')


def _measure(prediction, observed, free):
    """Group suffix replicates with identical forecasts. Never count obstacles."""
    p = prediction[:, free].ravel()
    if not np.all((p >= -1e-12) & (p <= 1+1e-12)):
        raise ValueError('Invalid marginal probabilities')
    p = p.clip(0., 1.)
    n = observed.shape[1]
    k = observed.sum(axis=1)[:, free].ravel()
    q = np.minimum(p, 1-p)
    rare = np.where(p <= .5, k, n-k)
    index = np.searchsorted(EDGES, q) + 2
    index[p == 0] = 0
    index[p == 1] = 1
    bins = np.stack([np.bincount(index, weights=v, minlength=len(BINS))
                     for v in (np.full_like(q, n), n*q, rare)], axis=-1)

    def brier(z):
        return ((k*(1-z)**2 + (n-k)*z**2)/n).mean()

    losses = []
    for floor in FLOORS:
        # Symmetric clipping yields a normalized Bernoulli distribution. The
        # planner only floors the realized probability, so report both.
        z = p.clip(floor, 1-floor)
        proper = -(k*np.log(z)+(n-k)*np.log1p(-z))/n
        ranking = -(k*np.log(np.maximum(p, floor)) +
                    (n-k)*np.log(np.maximum(1-p, floor)))/n
        losses.append((brier(z), proper.mean(), ranking.mean()))
    return bins, brier(p), np.array(losses)


def _world(seed, w, saved, graph):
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
    mse = ((expectation[:, :, None]-goals)**2).mean((1, 2, 3, 4))
    np.testing.assert_allclose(mse, np.array(saved['scores'][0]['mse'])[take],
                               rtol=0, atol=1e-13)
    return [_measure(p, y, start != 2) for p, y in zip(expectation, goals, strict=True)]


def _summary(h, worlds):
    bins, raw, losses = map(np.stack, zip(*worlds, strict=True))
    delta = losses-losses[:, :1]
    means = losses.mean(axis=0)
    changes = delta.mean(axis=0)
    errors = delta.std(axis=0, ddof=1)/np.sqrt(len(worlds))
    floors = [dict(floor=f, **{name: dict(mean=means[i,j], delta=changes[i,j],
                                          delta_se=errors[i,j])
                               for j, name in enumerate(METRICS)})
              for i, f in enumerate(FLOORS)]
    rates = []
    for label, (total, predicted, actual) in zip(BINS, bins.sum(axis=0), strict=True):
        rates.append(dict(bin=label, n=int(total), errors=int(actual),
                          predicted=predicted/total if total else None,
                          observed=actual/total if total else None))
    return dict(h=h, raw_brier=raw.mean(), bins=rates, floors=floors)


def run():
    r = json.loads((TRAIN/'summary.json').read_bytes())['result']
    raw = (TRAIN/'timescales.json').read_bytes()
    if (sha256(raw).hexdigest() != OBSERVATIONS or shared_run.digest(r) != SOURCE
            or r['pilot'] or len(r['worlds']) != 72):
        raise ValueError('Expected the 72 official 119 development worlds')
    curves = json.loads(raw)
    graph = previous.study.design.frozen()
    previous.study.certify118.audit(graph)
    worlds = [_world(r['seed']+i, w, saved, graph)
              for i, (w, saved) in enumerate(zip(r['worlds'], curves['worlds'], strict=True))]
    rows = [_summary(h, [w[i] for w in worlds]) for i, h in enumerate(KNOTS)]
    return dict(training=SOURCE, observations=OBSERVATIONS, worlds=len(worlds),
                trials_per_horizon=2*previous.PAIRS*len(worlds), baseline=FLOORS[0],
                bins='Pooled free sites, min(p,1-p). Ties count occupancy as rare.',
                metrics='Equal world means. Deltas vs baseline with paired world SE. '
                        'Brier and log loss clip p symmetrically. Ranking loss floors '
                        'only the observed probability. Logs in nats.',
                rows=rows)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, allow_nan=False, separators=(',', ':')))
