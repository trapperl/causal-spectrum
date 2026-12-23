"""068. Repeated CPU fit and rollout timings on a separate development sample."""
import argparse
from functools import partial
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
import rule_memory


BASE = 15_149_068
REPEATS = 7


def _serialized(model):
    return json.dumps(model.export(), separators=(',', ':'), allow_nan=False).encode()


def storage(model):
    """Array bytes exclude temporary work buffers, runtime and serialization."""
    arrays = vars(model.bank if isinstance(model, rollout_memory.Memory) else model)
    sizes = {k: v.nbytes for k, v in arrays.items()}
    return dict(arrays=sizes, array_bytes=sum(sizes.values()),
                compact_json_bytes=len(_serialized(model)))


def measure_calls(calls, encode):
    """Warm once, then rotate the first method each round. Check after timing."""
    names = tuple(calls)
    warm = {k: call() for k, call in calls.items()}
    reference = {k: encode(v) for k, v in warm.items()}
    samples = {k: [] for k in names}
    for i in range(REPEATS):
        j = i % len(names)
        for k in names[j:]+names[:j]:
            call = calls[k]
            start = perf_counter_ns()
            result = call()
            elapsed = perf_counter_ns()-start
            if encode(result) != reference[k]:
                raise ValueError('Timing repeat changed output for '+k)
            samples[k].append(elapsed)
            del result
    report = {k: dict(times_ns=ns, median_ms=median(ns)/1_000_000,
                      digest=sha256(reference[k]).hexdigest()) for k, ns in samples.items()}
    return warm, report


def crossover(fit, predict):
    """First K where compact costs at most packed for all call counts >= K."""
    def difference(table):
        return median(table['compact']['times_ns']) - median(table['packed']['times_ns'])

    extra, savings = difference(fit), -difference(predict)
    if savings < 0 or (savings == 0 and extra > 0):
        return None
    if extra <= 0:
        return 0
    return (extra+savings-1)//savings


def _states(path):
    return path.astype('<i8', copy=False).tobytes()


def benchmark():
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before launch')
    x, train = history(BASE, N, 68001)
    single = np.repeat([0, 1], N//2)[:, None]
    delta = measure(BASE, train, single, 68002)[:, 0]-x[:, -4:]
    query, _ = history(BASE, 16, 68003)
    plans = stream(BASE, 68004).integers(0, 2, size=(16, STEPS), dtype=np.uint8)
    for a in (x, delta, query, plans):
        a.flags.writeable = False

    calls = dict(compact=partial(rule_memory.fit, x, delta, bins=32, current=True),
                 rules=partial(rule_memory.fit, x, delta),
                 current=partial(rule_memory.fit, x, delta, current=True),
                 fine=partial(rule_memory.fit, x, delta, bins=32),
                 packed=partial(rollout_memory.fit, x, delta))
    models, fit = measure_calls(calls, _serialized)
    sizes = {k: storage(v) for k, v in models.items()}
    timings = {}
    for n in (1, 16):
        batch = {k: partial(model.rollout, query[:n], plans[:n]) for k, model in models.items()}
        _, timings[str(n)] = measure_calls(batch, _states)
    return dict(study='068', base=BASE, training_rows=N, device='cpu', steps=STEPS,
                python=platform.python_version(), numpy=np.__version__, warmups=1,
                repeats=REPEATS, order=list(calls), rotate_left_per_round=1,
                prefix_sharing=False, storage=sizes, fit=fit, by_batch=timings,
                crossover_calls={k: crossover(fit, times) for k, times in timings.items()})


def save(folder, report):
    folder = folder.resolve(strict=True)
    if RUNS.resolve() != RUNS or folder.parent != RUNS or not folder.is_dir():
        raise ValueError('Choose an existing run directory directly under runs/')
    data = json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n'
    if len(data.encode()) >= 12*1024:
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
