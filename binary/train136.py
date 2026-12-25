"""136. Freeze the learned integer selectors before evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

import study136 as s

HERE = Path(__file__).resolve().parent
SOURCES = ('train136', 'study136', 'decide136', 'trees136', 'holdout136', 'world136',
           'except135', 'geometry135', 'reference135', 'study134', 'adapt134',
           'spread133', 'influence133', 'bridge131', 'study130', 'run130', 'forest130',
           'table130', 'read130', 'motion129', 'reference129', 'world129', 'world126',
           'scope_flow', 'scope_design')


def encode(x):
    return json.dumps(x, separators=(',', ':'), sort_keys=True, allow_nan=False)


def digest(x):
    return sha256(encode(x).encode()).hexdigest()


def environment(times, reference):
    return dict(seconds=times, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
                system=platform.system(), device='cpu', reference=reference)


def hashes(names):
    return {k: sha256((HERE/(k+'.py')).read_bytes()).hexdigest() for k in names}


def batches(split, table, model=None, reference=False):
    rows = []
    count = s.world.BATCHES[split]
    for i in range(count):
        rows.append(s.evaluate(*s.world.inputs(split, i), table, model, reference))
        if (i+1) % 32 == 0:
            print(f'{split} {i+1}/{count}', file=sys.stderr, flush=True)
    return rows


def table():
    if np.__version__ != '2.3.5':
        raise ValueError('Expected the pinned generator')
    return s.bridge131.load_table()


def run(out, audit=False, reference=False):
    file = out/'model.json'
    if reference and not audit:
        raise ValueError('Reference is only for replay')
    if file.exists() and not audit:
        raise FileExistsError('Use a clean destination or --audit')
    weights = table()
    start = time.perf_counter()
    rows = batches(s.world.TRAIN, weights, reference=reference)
    elapsed = dict(examples=time.perf_counter()-start)
    start = time.perf_counter()
    model = s.fit(rows)
    elapsed['fit'] = time.perf_counter()-start
    result = dict(study=136, root=s.world.ROOTS[s.world.TRAIN], files=hashes(SOURCES),
                  table=s.bridge131.TABLE_SHA, model=model)
    env = environment(elapsed, reference)
    key = digest(result)
    if audit:
        old = json.loads(file.read_bytes())
        if old['result'] != result or old['sha256'] != key:
            raise ValueError('Training replay mismatch')
    else:
        out.mkdir(parents=True, exist_ok=True)
        with file.open('x') as f:
            f.write(encode(dict(result=result, sha256=key, environment=env))+'\n')
    print(encode(dict(audited=audit, sha256=key, training=model['training'], environment=env)))


def load(out):
    doc = json.loads((out/'model.json').read_bytes())
    r = doc['result']
    if (r['study'] != 136 or digest(r) != doc['sha256'] or r['files'] != hashes(SOURCES)
            or r['table'] != s.bridge131.TABLE_SHA or r['root'] != s.world.ROOTS[s.world.TRAIN]
            or r['model']['training']['worlds'] != s.world.BATCHES[s.world.TRAIN]*s.world.BATCH):
        raise ValueError('Unexpected weights, source or training data')
    return r['model'], doc['sha256']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--reference', action='store_true')
    run(**vars(parser.parse_args()))
