"""Post-fit check of integer timing, conditional on the original quantized trace."""
from fractions import Fraction
from itertools import combinations
import json

import numpy as np

import shared_run
import train124 as fit


timing = fit.timing


def _reference(worlds):
    """Explicit differences and rational row reduction, independent of the moment shortcut."""
    rows = []
    for w in worlds:
        for g in w['goals']:
            candidates = []
            for step, _, _, one, _, two in g['branches']:
                x = timing.features(g['trace'], g['error'], g['depth'], step)
                # The original reward term is constant for a given goal.
                candidates.append([*x, 4608*int(one == 0)-one, 4608*int(two == 0)-two])
            rows.extend([a-b for a, b in zip(i, j, strict=True)] for i, j in combinations(candidates, 2))
    p = len(timing.NAMES)
    table = np.asarray(rows, dtype=np.int64)
    gram = table[:, :p].T@table
    a = [[Fraction(int(v)+timing.RIDGE*int(i == j)) for j, v in enumerate(row)]
         for i, row in enumerate(gram)]
    for k in range(p):
        a[k] = [v/a[k][k] for v in a[k]]
        for i in range(p):
            if i != k:
                a[i] = [x-a[i][k]*y for x, y in zip(a[i], a[k], strict=True)]
    return {name: [row[j-2] for row in a] for j, name in enumerate(fit.TARGETS)}


def _check(name, cases, beta, weights):
    changes, certified = [], 0
    for seed, d, error, trace, paid_step in cases:
        features = {t: timing.features(trace, error, d, t) for t in timing.steps(d)}
        def score(t, w):
            return sum(x*y for x, y in zip(features[t], w, strict=True))
        exact = max(features, key=lambda t: score(t, beta))
        best = max(features, key=lambda t: score(t, weights))
        if paid_step is not None and paid_step[name] != best:
            raise ValueError('Timing differs from executed plan')
        if exact != best:
            changes.append([seed, d, exact, best])
        # Each rounded coefficient moves at most 1/2. If every rival's deficit
        # is larger than half the feature L1 distance, the winner cannot change.
        certified += all(2*(score(best, weights)-score(t, weights)) >
                         sum(abs(x-y) for x, y in zip(features[t], features[best], strict=True))
                         for t in features if t != best)
    return dict(cases=len(cases), certified=certified, changes=changes)


def audit(data, model, record):
    r = record['result']
    if (record['study'] != 124 or shared_run.digest(r) != record['sha256']
            or shared_run.digest(data) != model['source'] or fit.train(data) != model):
        raise ValueError('Changed study evidence')
    beta = _reference(data['worlds'])
    train = [(w['seed'], g['depth'], g['error'], g['trace'], None)
             for w in data['worlds'] for g in w['goals']]
    paid = []
    saturation = samples = 0
    for w in r['worlds']:
        for t in w['tasks']:
            s = t['scores']['log']
            trace = s['confidence']['trace']
            samples += len(trace)
            saturation += sum(gap == 65535 for gap, _ in trace)
            if s['expected_error']:
                paid.append((w['seed'], t['depth'], s['expected_error'], trace,
                             {k: t['scores'][k]['confidence']['step'] for k in fit.TARGETS}))
    arms = {}
    for k, w in model['weights'].items():
        if [round(v*timing.SCALE) for v in beta[k]] != w:
            raise ValueError('Independent rational solution disagrees')
        arms[k] = dict(worst_score=8*sum(map(abs, w)), max_weight=max(map(abs, w)),
                       training=_check(k, train, beta[k], w), paid=_check(k, paid, beta[k], w))
    return dict(source=record['sha256'], samples=samples, at_cap=saturation, arms=arms)


if __name__ == '__main__':
    def read(name):
        return json.loads((fit.FOLDER/(name+'.json')).read_bytes())
    print(shared_run.encode(audit(read('training'), read('model'), read('summary'))).decode())
