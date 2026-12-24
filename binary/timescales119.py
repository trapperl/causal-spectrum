"""Supplemental 119 test. How long does a first action remain predictable?

Relearn the exact same maps and check their digests. Use separate starts and
paired random suffixes. Forecast both branches before simulating any outcomes.
"""
import json
from pathlib import Path

import numpy as np

import scope_counter as study


ROOT = Path(__file__).resolve().parents[1]/'results/119-counter'
HORIZONS = (1, 2, 4, 8, 16, 24, 32, 64)
SCALES = (1, 4, 12)
PAIRS = 16


def _forecasts(graph, routes, start):
    children = np.stack([study.design.predict(graph, start, routes[b], b) for b in (0, 1)])
    flow = study.flow.Flow(routes, start)
    return np.stack([flow.project(children, h-1) for h in HORIZONS])


def _outcomes(start, truth, target, suffixes):
    """Each pair shares every command after the randomized first intervention."""
    children = np.stack([study.world.step(start, target, moves) for moves in truth])
    state = np.repeat(children[:, None], len(suffixes), axis=1)
    snapshots = [state.copy()]
    for i, cmds in enumerate(suffixes.T, start=2):
        for b in (0, 1):
            subset = cmds == b
            if subset.any():
                state[:, subset] = study.world.step(state[:, subset], target, truth[b])
        if i in HORIZONS:
            snapshots.append(state.copy())
    return np.stack(snapshots)


def _pool(x, side):
    """Density in aligned, non-overlapping squares, no access to latent labels."""
    n = study.world.N//side
    return x.reshape(*x.shape[:-2], n, side, n, side).mean((-1, -3))


def _metrics(guess, observed, start, side):
    # First axis is time, second is first action, third is suffix pair.
    goal = _pool(observed == 1, side)
    forecast = _pool(guess, side)[:, :, None]
    free = start != 2
    uniform = _pool(free*(np.count_nonzero(start == 1)/free.sum()), side)
    initial = _pool(start == 1, side)

    def loss(z):
        return np.square(goal-z).mean(axis=(-1, -2))

    correct = loss(forecast)
    other = loss(forecast[:, ::-1])
    margin = other-correct
    choice = (margin > 1e-12)+0.5*(np.abs(margin) <= 1e-12)
    def averages(x):
        return x.mean(axis=(1, 2)).tolist()
    return dict(scale=side, choice=averages(choice), mse=averages(correct),
                uniform=averages(loss(uniform)), persistence=averages(loss(initial)),
                blind=averages(loss(forecast.mean(axis=1, keepdims=True))),
                tied=averages(np.abs(margin) <= 1e-12))


def _row(seed, w, graph):
    group = w['group']
    src, truth, target = study._setting(seed, group)
    c = study._calibrate(seed, group, graph, src, truth, target)
    maps = study._models(graph, c, lambda b, x: study.world.step(x, target, truth[b]))[0]
    routes = maps['safe']
    if study.old.grid._hash(routes.astype('<i4')) != w['scores']['safe']['routes']:
        raise ValueError('Different inferred map')
    start = study.patches._scenes(seed, 119103, 1)[0]
    guess = _forecasts(graph, routes, start)
    suffixes = np.random.default_rng([seed, 119104]).integers(2, size=(PAIRS, max(HORIZONS)-1))
    observed = _outcomes(start, truth, target, suffixes)
    return dict(seed=seed, group=group, outcomes=study.old.grid._hash(observed),
                scores=[_metrics(guess, observed, start, side) for side in SCALES])


def _aggregate(rows, idx):
    data = [w['scores'][idx] for w in rows]
    values = {k: np.array([r[k] for r in data]) for k in data[0] if k != 'scale'}
    def se(x):
        return (x.std(axis=0, ddof=1)/np.sqrt(len(data))).tolist()
    direct = np.array([w['scores'][0]['choice'] for w in rows])
    means = {k: x.mean(axis=0) for k, x in values.items()}
    skill = {k: (1-means['mse']/means[k]).tolist() for k in ('uniform', 'persistence', 'blind')}
    return dict(scale=SCALES[idx], choice_se=se(values['choice']),
                delta_vs_cells_se=se(values['choice']-direct), skill=skill,
                **{k: v.tolist() for k, v in means.items()})


def run(record):
    r = record['result']
    if record['study'] != 119 or study.shared_run.digest(r) != record['sha256']:
        raise ValueError('Expected intact experiment 119')
    graph = study.design.frozen()
    study.certify118.audit(graph)
    rows = [_row(r['seed']+i, w, graph) for i, w in enumerate(r['worlds'])]
    return dict(source=record['sha256'], pilot=r['pilot'], horizons=list(HORIZONS),
                pairs=PAIRS, summary=[_aggregate(rows, i) for i in range(len(SCALES))], worlds=rows)


if __name__ == '__main__':
    print(json.dumps(run(json.loads((ROOT/'summary.json').read_bytes())),
                     sort_keys=True, separators=(',', ':'), allow_nan=False))
