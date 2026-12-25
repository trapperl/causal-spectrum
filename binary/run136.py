"""136. Score frozen selectors, or replay them with reference calculations."""
import argparse
import json
from pathlib import Path
import time

import assess136
import train136 as t


def experiment(out, pilot, reference):
    table = t.table()
    model, key = t.load(out)
    w = t.s.world
    result = dict(study=136, model_sha256=key, table_sha256=t.s.bridge131.TABLE_SHA,
                  files=t.hashes(('assess136', 'run136')), pilot=pilot, roots=w.ROOTS,
                  batch=w.BATCH, quota=t.s.QUOTA, proxies=w.PROXIES,
                  graph=t.s.motion.world126.scope_flow.design.ORIGIN, test={})
    times = {}
    for split in (w.PILOT if pilot else w.FINAL):
        start = time.perf_counter()
        rows = t.batches(split, table, model, reference)
        result['test'][split] = assess136.summarize(rows, split)
        times[split] = time.perf_counter()-start
    result['decision'] = assess136.decision(result['test'], pilot)
    return dict(result=result, sha256=t.digest(result), environment=t.environment(times, reference))


def run(out, pilot=False, audit=False, reference=False):
    path = out/('pilot.json' if pilot else 'summary.json')
    if reference and not audit:
        raise ValueError('Reference is only for replay')
    if audit:
        old = json.loads(path.read_bytes())
    elif path.exists():
        raise FileExistsError('Use a clean destination or --audit')
    doc = experiment(out, pilot, reference)
    if audit:
        if old['result'] != doc['result'] or old['sha256'] != doc['sha256']:
            raise ValueError('Replay mismatch')
    else:
        with path.open('x') as f:
            f.write(t.encode(doc)+'\n')
    print(t.encode(dict(audited=audit, sha256=doc['sha256'], environment=doc['environment'],
                        decision=doc['result']['decision'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--audit', action='store_true')
    p.add_argument('--reference', action='store_true')
    run(**vars(p.parse_args()))
