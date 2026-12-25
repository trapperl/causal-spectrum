"""133. Run the paired CPU study, or replay every forecast against a saved record."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

import assess133
import spread133
import study133 as s


HERE = Path(__file__).resolve().parent
SOURCES = ('run133', 'assess133', 'study133', 'influence133', 'spread133',
           'bridge131', 'run130', 'study130', 'forest130', 'table130', 'read130',
           'motion129', 'reference129', 'world129', 'world126', 'scope_flow', 'scope_design')


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False)


def experiment(pilot, reference):
    if np.__version__ != '2.3.5':
        raise ValueError('Expected NumPy 2.3.5 for the pinned generator')
    table = s.bridge131.load_table()
    batches = s.PRACTICE if pilot else s.BATCHES
    result = dict(seeds=s.ROOTS, batch=s.BATCH, batches=batches, proxies=s.PROXIES,
                  table_sha256=s.bridge131.TABLE_SHA, bytes=table.nbytes,
                  graph=s.motion.world126.scope_flow.design.ORIGIN,
                  files={name: sha256((HERE/(name+'.py')).read_bytes()).hexdigest()
                         for name in SOURCES}, test={})
    score = spread133.measure_reference if reference else spread133.measure
    times = {}
    for split in (s.PILOT if pilot else s.FINAL):
        start = time.perf_counter()
        rows = []
        for i in range(batches):
            rows.append(s.evaluate(*s.inputs(split, i), table, score))
            if (i+1) % 64 == 0:
                print(f'{split} {i+1}/{batches}', file=sys.stderr, flush=True)
        result['test'][split] = assess133.summarize(rows, batches*s.BATCH)
        times[split] = time.perf_counter()-start
    result['decision'] = assess133.decision(result['test'], pilot)
    digest = sha256(encode(result).encode()).hexdigest()
    env = dict(seconds=times, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               python=platform.python_version(), numpy=np.__version__, system=platform.system(),
               machine=platform.machine(), device='cpu', reference=reference)
    return dict(study=133, pilot=pilot, result=result, sha256=digest, environment=env)


def run(out, pilot=False, audit=False, reference=False):
    file = out/('pilot.json' if pilot else 'summary.json')
    if reference and not audit:
        raise ValueError('Use --reference with --audit')
    if audit:
        old = json.loads(file.read_bytes())
    elif file.exists():
        raise FileExistsError('Use a fresh destination or --audit')
    record = experiment(pilot, reference)
    if audit:
        for key in ('study', 'pilot', 'result', 'sha256'):
            if old[key] != record[key]:
                raise ValueError('Replay mismatch in '+key)
    else:
        out.mkdir(parents=True, exist_ok=True)
        with file.open('x') as f:
            f.write(encode(record)+'\n')
    print(encode(dict(audited=audit, sha256=record['sha256'], environment=record['environment'],
                      decision=record['result']['decision'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--reference', action='store_true', help='use the unpacked 110 graph for scoring')
    run(**vars(parser.parse_args()))
