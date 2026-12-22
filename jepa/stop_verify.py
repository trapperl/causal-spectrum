"""Audit decisions and view accounting, then optionally reproduce one panel per case."""
import json
from hashlib import sha256

import numpy as np

from .model import JEPA
from .stop_experiment import cases, panel, report
from .stop_policy import STAGES, learn_threshold
from .stop_world import N, arguments


def check(row, threshold):
    history = row['history']
    assert tuple(h['views'] for h in history) == STAGES
    first = None
    for h in history:
        assert np.isclose(h['strength'], min(h['gap'], h['separation']))
        passes = h['strength'] >= threshold
        assert h['accepted'] == passes
        if passes and first is None:
            first = h
    assert row['decision'] == (first['proposed'] if first else None)
    assert row['views'] == (first['views'] if first else 8)
    assert ('events' in row) == (first is not None and row['truth'] is not None)
    if 'events' in row:
        for name, e in row['events'].items():
            assert e['n'] == N == e['correct']+e['wrong']+e['abstain']
            if name == 'adaptive':
                assert sum(e['stops'].values()) + e['abstain'] == N
                assert sum(int(t)*n for t, n in e['stops'].items()) + 8*e['abstain'] == e['views']
            else:
                assert e['views'] == N * dict(one=1, four=4, eight=8)[name]


def read_rows(folder, seeds):
    return [r for s in seeds for d in range(4)
            for r in json.loads((folder/'panels'/f'{s}-{d}.json').read_text())]


def verify(folder):
    data = json.loads((folder/'stopping.json').read_text())
    raw = (folder/'calibration.json').read_bytes()
    assert sha256(raw).hexdigest() == data['calibration_sha256']
    cal = json.loads(raw)
    assert learn_threshold(cal['records']) == cal['fit']
    assert cal['fit']['threshold'] == data['threshold']
    rows = read_rows(folder, data['seeds'])
    expected = [(s, d, *c) for s in data['seeds'] for d in range(4) for c in cases()]
    assert expected == [(r['seed'], r['display'], r['kind'], r['truth'], r['noise']) for r in rows]
    for row in rows:
        check(row, data['threshold'])
    assert report(rows) == data['summary']
    print('Verified calibration, decisions, view totals and summaries for', len(rows), 'panels')
    return rows, data['threshold']


def main():
    args = arguments()
    rows, threshold = verify(args.out)
    seed = rows[0]['seed']
    teacher = JEPA.load(args.switches / f'{seed}-baseline' / 'step-320.npz')
    for kind, count, sigma in cases():
        current = panel(teacher, seed, 0, kind, count, sigma, threshold)
        saved = next(r for r in rows if (r['seed'],r['display'],r['kind'],r['truth'],r['noise'])
                     == (seed, 0, kind, count, sigma))
        for key in ('decision', 'views', 'events'):
            assert saved.get(key) == current.get(key)
        for a, b in zip(current['history'], saved['history']):
            assert a['proposed'] == b['proposed'] and a['accepted'] == b['accepted']
            np.testing.assert_allclose(a['strength'], b['strength'], atol=1e-6)
    print('Reproduced all', len(cases()), 'conditions for seed', seed, 'display 0')


if __name__ == '__main__':
    main()
