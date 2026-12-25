"""137. Frozen 136 allocator, compared on fresh CPU cohorts."""
import argparse
import json
from pathlib import Path
import sys
import time

import allocate137 as a
import assess137 as stats
import train136 as t

FROZEN = Path('results/136-selector')
KEY = 'f763c0152a7eea01b2d01f0020064440a00a7c97bc1625854e6f76bde0efd410'


def weights():
    model, key = t.load(FROZEN)
    if key != KEY:
        raise ValueError('Expected the frozen experiment 136 model')
    return t.table(), model


def experiment(pilot, reference):
    table, model = weights()
    rows, elapsed = {}, {}
    for split in (a.PILOT if pilot else a.FINAL):
        start = time.perf_counter()
        rows[split] = [a.evaluate(*a.inputs(split, j), table, model, reference)
                       for j in range(a.GROUPS[split])]
        elapsed[split] = time.perf_counter()-start
        print(f'{split} {len(rows[split])} cohorts in {elapsed[split]:.2f}s', file=sys.stderr, flush=True)
    result = dict(study=137, pilot=pilot, roots=a.ROOTS, groups=a.GROUPS, batch=a.N,
                  quotas=list(a.QUOTAS), proxies=a.w.PROXIES, scale=stats.SCALE,
                  arms=list(stats.ARMS), rule_order=list(a.RULES), family_order=list(a.FAMILIES),
                  files=t.hashes(('run137', 'allocate137', 'assess137', 'assess131')),
                  table_sha256=a.bridge131.TABLE_SHA, model_sha256=KEY,
                  **stats.summarize(rows, pilot))
    return dict(result=result, sha256=t.digest(result), environment=t.environment(elapsed, reference))


def run(out, pilot=False, audit=False):
    path = out/('pilot.json' if pilot else 'summary.json')
    if audit:
        old = json.loads(path.read_bytes())
    elif path.exists():
        raise FileExistsError('Use --audit to verify existing results')
    doc = experiment(pilot, audit)
    if audit:
        if old['result'] != doc['result'] or old['sha256'] != doc['sha256']:
            raise ValueError('Reference replay mismatch')
    else:
        out.mkdir(parents=True, exist_ok=True)
        with path.open('x') as dest:
            dest.write(t.encode(doc)+'\n')
    print(t.encode(dict(audited=audit, sha256=doc['sha256'], environment=doc['environment'],
                        decision=doc['result']['decision'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path, nargs='?', default=Path('results/137-allocation'))
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--audit', action='store_true')
    run(**vars(p.parse_args()))
