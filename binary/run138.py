"""138. Fresh cohorts from the 137 distribution, with disjoint practice roots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from allocate137 import FAMILIES, N, QUOTAS, FINAL
import assess138
import train138 as train
import world136 as w

PILOT = dict(zip(FINAL, range(16800138, 16800145), strict=True))
FINAL_ROOTS = dict(zip(FINAL, range(23800000, 23800007), strict=True))


def inputs(roots, split, index):
    """Reproduce 137's draw order without changing its frozen stream registry."""
    if split not in FINAL or not isinstance(index, int) or not 0 <= index < 128:
        raise ValueError('Invalid cohort')
    env, panels, future, sims, families, shapes, positions = (
        np.random.default_rng([roots[split], index, j]) for j in range(7))
    if split == 'mixed':
        codes = families.integers(len(FAMILIES), size=N)
    else:
        codes = np.full(N, FAMILIES.index(split))
    labels = np.empty((N, w.N, w.N, 2), bool)
    for code in np.unique(codes):
        kind = FAMILIES[code]
        rows = codes == code
        size = int(rows.sum())
        if kind in ('familiar', 'transfer'):
            labels[rows] = w.world._hidden(env, size, kind == 'transfer')
            continue
        base = w.world._smooth(env, size)
        flip = env.integers(2, size=(size, 1, 1)).astype(bool)
        if kind == 'novel':
            subtype = shapes.integers(3, size=size)
            mask = np.empty_like(base)
            for j, name in enumerate(('band', 'four', 'irregular')):
                count = int((subtype == j).sum())
                if count:
                    mask[subtype == j] = w._mask(name, positions, count, False)
        else:
            mask = w._mask(kind, positions, size, False)
        labels[rows] = np.stack((base, base ^ flip ^ mask), axis=-1)
    episode = w.world.Episode(labels, *w.world._boards(panels, N),
                              *w.world._forecasts(future, (N,)))
    return episode, w.world._forecasts(sims, (N, w.PROXIES))


def stream(args):
    split, pilot, audit, weights = args
    roots = PILOT if pilot else FINAL_ROOTS
    start = time.perf_counter()
    rows = [train.s.evaluate(*inputs(roots, split, i), *weights, reference=audit)
            for i in range(2 if pilot else 128)]
    seconds = time.perf_counter()-start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'{split} {len(rows)} cohorts in {seconds:.2f}s', file=sys.stderr, flush=True)
    return split, rows, seconds, peak


def run(out, pilot=False, audit=False, workers=1):
    path = out/('pilot.json' if pilot else 'summary.json')
    if path.exists() != audit or not 1 <= workers <= len(FINAL):
        raise ValueError('Check output, audit flag and worker count')
    if assess138.RULES != train.s.RULES:
        raise ValueError('Different rule order')
    table, old, models, key = train.load(out)
    files = train.t.hashes(('run138', 'assess138'))
    if not pilot:
        frozen = json.loads((out/'pilot.json').read_bytes())
        prior = frozen['result']
        if (frozen['sha256'] != train.t.digest(prior) or prior['model_sha256'] != key
                or not prior['pilot'] or prior['files'] != files or prior['roots'] != PILOT):
            raise ValueError('Different from practice model or scoring code')
    work = [(name, pilot, audit, (table, old, models)) for name in FINAL]
    start = time.perf_counter()
    if workers == 1:
        data = list(map(stream, work))
    else:
        with ProcessPoolExecutor(workers) as pool:
            data = list(pool.map(stream, work))
    elapsed = dict(wall=time.perf_counter()-start, streams={s: sec for s, _, sec, _ in data})
    rows = {s: r for s, r, _, _ in data}
    result = dict(study=138, pilot=pilot, batch=N, quotas=list(QUOTAS), proxies=w.PROXIES,
                  roots=PILOT if pilot else FINAL_ROOTS, arms=list(assess138.ARMS),
                  model_sha256=key, files=files,
                  **assess138.summarize(rows, pilot))
    env = train.t.environment(elapsed, audit)
    env.update(workers=workers, max_worker_rss_kib=max(row[3] for row in data))
    doc = dict(result=result, sha256=train.t.digest(result), environment=env)
    if audit:
        saved = json.loads(path.read_bytes())
        if saved['sha256'] != doc['sha256'] or saved['result'] != result:
            raise ValueError('Reference replay mismatch')
    else:
        with path.open('x') as f:
            f.write(train.t.encode(doc)+'\n')
    print(train.t.encode(dict(audited=audit, sha256=doc['sha256'], environment=env,
                              decision=result['decision'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path, nargs='?', default=train.OUT)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--audit', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    run(**vars(p.parse_args()))
