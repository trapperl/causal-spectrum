"""130. Fit and evaluate on a single CPU, or regenerate and verify the evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np

import study130 as s


HERE = Path(__file__).resolve().parent
SOURCES = ('run130', 'study130', 'forest130', 'table130', 'read130', 'motion129', 'reference129',
           'world129', 'world126', 'scope_flow', 'scope_design')
WEIGHTS = 'model.u16'


def load(path):
    raw = Path(path).read_bytes()
    weights = np.frombuffer(raw, dtype='<u2').reshape(3, len(s.model.orbits()[1]))
    if weights.min() == 0 or weights.max() >= s.model.Q:
        raise ValueError('Invalid table')
    return weights


def experiment(pilot):
    if np.__version__ != '2.3.5':
        raise ValueError('Expected the pinned NumPy generator')
    t = time.perf_counter()
    model, counts = s.train()
    elapsed = dict(fit=time.perf_counter()-t)
    result = dict(seeds=s.ROOTS, fit_worlds=s.TRAIN_BATCHES*s.BATCH, batch=s.BATCH,
                  examples=counts, bytes=model.nbytes, table_sha256=sha256(model.tobytes()).hexdigest(),
                  graph=s.m.world126.scope_flow.design.ORIGIN,
                  files={name: sha256((HERE/(name+'.py')).read_bytes()).hexdigest() for name in SOURCES},
                  test={})
    for split in (s.PILOT if pilot else s.FINAL):
        start = time.perf_counter()
        rows = [s.evaluate(s.episode(split, i), model) for i in range(4 if pilot else s.TEST_BATCHES)]
        result['test'][split] = s.summarize(rows)
        elapsed[split] = time.perf_counter()-start
    result['decision'] = s.decision(result['test'], pilot)
    environment = dict(seconds=elapsed, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       python=platform.python_version(), numpy=np.__version__, system=platform.system(),
                       machine=platform.machine(), device='cpu')
    digest = sha256(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(study=130, pilot=pilot, result=result, sha256=digest, environment=environment), model


def run(out, pilot=False, audit=False):
    file = out/('pilot.json' if pilot else 'summary.json')
    weights = out/WEIGHTS
    if not audit and (file.exists() or (not pilot and weights.exists())):
        raise FileExistsError('Use a fresh destination or --audit')
    record, model = experiment(pilot)
    if audit:
        old = json.loads(file.read_bytes())
        for k in ('study', 'pilot', 'result', 'sha256'):
            if old[k] != record[k]:
                raise ValueError('Replay mismatch in '+k)
        if not pilot:
            np.testing.assert_array_equal(load(weights), model)
    else:
        out.mkdir(parents=True, exist_ok=True)
        if not pilot:
            with weights.open('xb') as f:
                f.write(model.tobytes())
        with file.open('x') as f:
            json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n')
    print(json.dumps(dict(audited=audit, digest=record['sha256'], environment=record['environment'],
                          decision=record['result']['decision']), sort_keys=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--audit', action='store_true')
    run(**vars(p.parse_args()))
