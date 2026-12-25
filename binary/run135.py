"""135. Run the paired CPU study, or replay every forecast against a saved record."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

import assess135
import study135 as s


HERE = Path(__file__).resolve().parent
SOURCES = ('run135', 'assess135', 'study135', 'except135', 'geometry135', 'world135',
           'reference135', 'study134', 'adapt134', 'spread133', 'influence133',
           'bridge131', 'run130', 'study130', 'forest130', 'table130', 'read130',
           'motion129', 'reference129', 'world129', 'world126', 'scope_flow', 'scope_design')


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False)


def experiment(pilot, reference):
    if np.__version__ != '2.3.5':
        raise ValueError('Expected NumPy 2.3.5 for the pinned generator')
    table = s.bridge131.load_table()
    result = dict(seeds=s.world.ROOTS, batch=s.world.BATCH, batches=s.world.BATCHES,
                  proxies=s.world.PROXIES, min_pairs=s.rule.MIN_PAIRS,
                  table_sha256=s.bridge131.TABLE_SHA, bytes=table.nbytes,
                  graph=s.motion.world126.scope_flow.design.ORIGIN,
                  files={name: sha256((HERE/(name+'.py')).read_bytes()).hexdigest()
                         for name in SOURCES}, test={})
    times = {}
    streams = s.world.PILOT if pilot else s.world.FINAL
    match = []
    for split in streams:
        start = time.perf_counter()
        batches = s.world.BATCHES[split]
        rows = []
        for i in range(batches):
            rows.append(s.evaluate(*s.world.inputs(split, i), table, reference))
            if (i+1) % 64 == 0:
                print(f'{split} {i+1}/{batches}', file=sys.stderr, flush=True)
        result['test'][split] = assess135.summarize(rows, split)
        if split in streams[-2:]:
            match.append(rows)
        times[split] = time.perf_counter()-start
    result['matched'] = assess135.matched(*match)
    result['decision'] = assess135.decision(result['test'], pilot)
    digest = sha256(encode(result).encode()).hexdigest()
    env = dict(seconds=times, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               python=platform.python_version(), numpy=np.__version__, system=platform.system(),
               machine=platform.machine(), device='cpu', reference=reference)
    return dict(study=135, pilot=pilot, result=result, sha256=digest, environment=env)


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
    parser.add_argument('--reference', action='store_true', help='replay placement, geometry and forecasts with reference calculations')
    run(**vars(parser.parse_args()))
