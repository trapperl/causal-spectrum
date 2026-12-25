"""138. Fit two extensions on the original 136 training pairs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

import run137
import study138 as s
import train136 as t

OUT = Path('results/138-value')
SOURCES = ('value138', 'study138', 'train138', 'allocate137', 'run137', 'assess137', 'assess131')
W = s.a.w


def fit(rows, old):
    features = np.concatenate([r['features'] for r in rows])
    errors = np.concatenate([r['errors'] for r in rows])
    target = errors[:, 0]-errors[:, 1]
    if len(rows) != W.BATCHES[W.TRAIN] or len(features) != old['training']['worlds']:
        raise ValueError('Incomplete training data')
    prior = s.trees136.fit(features[:, :-len(s.EXTRA)], target)
    if prior != old['ask'] or errors.sum(0).tolist() != old['training']['errors'][3:1:-1]:
        raise ValueError('Failed to reproduce 136 training')
    models = dict(direct_fit=s.trees136.fit(features[:, :-2], target),
                  augmented=s.trees136.fit(features, target))
    return dict(study=138, root=W.ROOTS[W.TRAIN], files=t.hashes(SOURCES),
                previous=run137.KEY, table=s.a.bridge131.TABLE_SHA, worlds=len(target),
                public=old['public']+list(s.EXTRA), divisor=s.DIVISOR,
                pairs=sha256(b''.join(r['digest'] for r in rows)).hexdigest(),
                baseline_reproduced=True, models=models)


def load(out):
    table, old = run137.weights()
    doc = json.loads((out/'model.json').read_bytes())
    r = doc['result']
    if (r['study'] != 138 or doc['sha256'] != t.digest(r) or r['files'] != t.hashes(SOURCES)
            or r['root'] != W.ROOTS[W.TRAIN] or r['public'] != old['public']+list(s.EXTRA)
            or r['previous'] != run137.KEY or r['table'] != s.a.bridge131.TABLE_SHA
            or r['worlds'] != old['training']['worlds'] or r['divisor'] != s.DIVISOR):
        raise ValueError('Changed 138 model, source or training stream')
    return table, old, r['models'], doc['sha256']


def record(path, result, elapsed, audit):
    doc = dict(result=result, sha256=t.digest(result), environment=t.environment(elapsed, audit))
    if audit:
        saved = json.loads(path.read_bytes())
        if saved['sha256'] != doc['sha256'] or saved['result'] != result:
            raise ValueError('Replay mismatch')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            f.write(t.encode(doc)+'\n')
    print(t.encode(dict(audited=audit, sha256=doc['sha256'], environment=doc['environment'],
                        decision=result.get('decision'))))


def run(out, audit=False):
    path = out/'model.json'
    if path.exists() != audit:
        raise ValueError('Use --audit only for existing records')
    table, old = run137.weights()
    start = time.perf_counter()
    rows = [s.evaluate(*W.inputs(W.TRAIN, i)[:2], table, old, reference=audit)
            for i in range(W.BATCHES[W.TRAIN])]
    elapsed = dict(examples=time.perf_counter()-start)
    start = time.perf_counter()
    result = fit(rows, old)
    elapsed['fit'] = time.perf_counter()-start
    record(path, result, elapsed, audit)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path, nargs='?', default=OUT)
    p.add_argument('--audit', action='store_true')
    run(**vars(p.parse_args()))
