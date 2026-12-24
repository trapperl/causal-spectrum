"""Transfer test. Predict a later search failure without fitting a failure detector."""
import json
from pathlib import Path

import numpy as np

import shared_run


ROOT = Path(__file__).resolve().parents[1]/'results/122-retain'
SIGNALS = ('learned', 'kept', 'local', 'margin')


def _estimate(matrix):
    """Independent worlds, one goal per world. Paired AUC comparisons share both classes."""
    mean = float(matrix.mean())
    se = float(np.sqrt(sum(matrix.mean(axis=i).var(ddof=1)/matrix.shape[1-i]
                           for i in (0, 1))))
    return dict(value=mean, se=se, supported=mean > 2*se)


def compare(scores):
    hits = [s for s in scores if s['reached']]
    misses = [s for s in scores if not s['reached']]
    result = dict(successes=len(hits), failures=len(misses))
    if min(len(hits), len(misses)) < 5:
        return dict(**result, enough=False)
    matrices = {}
    for k in SIGNALS:
        a = np.array([s['confidence'][k] for s in hits])
        b = np.array([s['confidence'][k] for s in misses])
        diff = a[:, None]-b
        if not np.isfinite(diff).all():
            raise ValueError('Nonfinite warning score')
        matrices[k] = (diff > 0)+.5*(diff == 0)
    auc = {k: float(m.mean()) for k, m in matrices.items()}
    tests = {k: _estimate(matrices['learned']-matrices[k]) for k in SIGNALS[1:]}
    tests['chance'] = _estimate(matrices['learned']-.5)
    return dict(**result, enough=True, auc=auc, tests=tests,
                transfer=all(tests[k]['supported'] for k in ('chance', 'margin', 'kept')))


def run(record):
    r = record['result']
    if record['study'] != 122 or shared_run.digest(r) != record['sha256']:
        raise ValueError('Expected intact 122 record')
    scores = [w['tasks'][-1]['scores']['log'] for w in r['worlds']]
    viable = [s for s in scores if not s['drop'] or s['drop'] > 8]
    return dict(source=record['sha256'], horizon=32, step=8, all=compare(scores),
                still_alive=compare(viable))


if __name__ == '__main__':
    print(json.dumps(run(json.loads((ROOT/'summary.json').read_bytes())), sort_keys=True))
