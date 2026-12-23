"""067. Unscored CPU measurements on fresh development histories."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np

from direct_control import N, history
from glide_scene import stream
from night_store import RUNS
from rollout_control import STEPS, measure
import rollout_memory


BASE = 15_139_067
REPEATS = 7


def storage(model, arrays):
    """Count trained array payloads and the complete compact JSON model separately."""
    sizes = {name: a.nbytes for name, a in arrays.items()}
    data = json.dumps(model.export(), separators=(',', ':'), allow_nan=False).encode()
    return dict(arrays=sizes, array_bytes=sum(sizes.values()), compact_json_bytes=len(data))


def latency(models, query, actions):
    """Time only rollout, then check all four channels against the model's warmup."""
    names = tuple(models)
    reference = {k: model.rollout(query, actions).copy() for k, model in models.items()}
    samples = {k: [] for k in names}
    for i in range(REPEATS):
        for k in (names if i % 2 == 0 else names[::-1]):
            model = models[k]
            start = perf_counter_ns()
            path = model.rollout(query, actions)
            elapsed = perf_counter_ns()-start
            np.testing.assert_array_equal(path, reference[k], strict=True)
            samples[k].append(elapsed)
    return {k: dict(median_ms=median(times)/1_000_000, times_ns=times,
                    state_digest=sha256(reference[k].astype('<i8').tobytes()).hexdigest())
            for k, times in samples.items()}


def benchmark():
    import rule_memory
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before launch')
    x, train = history(BASE, N, 67001)
    single = np.repeat([0, 1], N//2)[:, None]
    delta = measure(BASE, train, single, 67002)[:, 0]-x[:, -4:]
    query, _ = history(BASE, 16, 67003)
    plans = stream(BASE, 67004).integers(0, 2, size=(16, STEPS), dtype=np.uint8)
    for a in (x, delta, query, plans):
        a.flags.writeable = False
    models, fit_ms = {}, {}
    for key, fit in [('rules', rule_memory.fit), ('packed', rollout_memory.fit)]:
        start = perf_counter_ns()
        models[key] = fit(x, delta)
        fit_ms[key] = (perf_counter_ns()-start)/1_000_000
    r, p = models['rules'], models['packed'].bank
    size = dict(rules=storage(r, dict(thresholds=r.thresholds, tables=r.tables, push=r.push)),
                packed=storage(models['packed'], dict(thresholds=p.thresholds, keys=p.keys,
                                                       labels=p.labels)))
    timings = {str(n): latency(models, query[:n], plans[:n]) for n in (1, 16)}
    return dict(study='067', base=BASE, training_rows=N, device='cpu', steps=STEPS,
                python=platform.python_version(), numpy=np.__version__, warmups=1,
                repeats=REPEATS, alternating_first='rules', prefix_sharing=False,
                fit_ms=fit_ms, storage=size, by_batch=timings)


def save(folder, report):
    folder = folder.resolve(strict=True)
    if RUNS.resolve() != RUNS or folder.parent != RUNS or not folder.is_dir():
        raise ValueError('Choose an existing run directory directly under runs/')
    data = json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n'
    if len(data.encode()) >= 8192:
        raise ValueError('Timing report exceeds size budget')
    with (folder/'cost.json').open('x', encoding='utf-8') as f:
        f.write(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = benchmark()
    save(args.out, result)
    print(json.dumps(result, allow_nan=False, indent=2))
