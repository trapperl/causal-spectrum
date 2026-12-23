"""Local cost of 026 recall from four displacement measurements.

Run with single-threaded BLAS. This is a separate CPU measurement, not part
of the 4090 run. All policies start with fitted parameters in host memory.
"""
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

import archive_experiment as ex
import archive_memory as memory
import record_archive as replay
import scientist_model as sm
from deploy_archive import MotorAdapter


def storage(model):
    active = model['live']['slots']
    archived = model['saved']

    def parameters(rows):
        return sum(len(s['op']['coef'])+1 for s in rows)
    return dict(active_equation_values=parameters(active),
                archived_equation_values=parameters(archived),
                signature_values=sum(len(s['key']) for s in archived),
                training_prototype_values=sum(len(s['raw']) for s in active),
                compact_archive_bytes=len(json.dumps(archived, separators=(',', ':')).encode()))


def benchmark(model, readings, repeats=9):
    """Compare the existing NumPy paths. There is no timing inside training."""
    if repeats < 3:
        raise ValueError('Need three or more rounds')
    store = memory.Archive.restore(model)
    four = store.live.snapshot()
    eight = four+tuple(sm.evaluate(s['op']) for s in store.saved)

    def fit(bank, x):
        return memory._fit(bank, memory._inference(x))[0]
    methods = dict(active=lambda x: fit(four, x), wide=lambda x: fit(eight, x),
                   gate=lambda x: memory.read(store, x)['gate'])
    for k in list(methods):
        adapter = MotorAdapter(model, k)
        methods[k+'_cached'] = lambda x, m=adapter: m.predict(x)['curve']
    reference = ex._measure(store, readings)[0]
    singletons = [readings[i:i+1, :1] for i in range(len(readings))]
    for k, fn in methods.items():
        for out in (fn(readings[:, :1]), np.concatenate([fn(x) for x in singletons])):
            np.testing.assert_allclose(out, reference[k.split('_')[0]], atol=1e-9, rtol=0)
    result = dict(rounds=repeats, test_worlds=len(readings), numpy=np.__version__,
                  storage=storage(model))
    for mode, batches in [('one_at_a_time', singletons), ('batched', [readings[:, :1]])]:
        samples = {k: [] for k in methods}
        for j in range(repeats):
            # Rotate timing order so each arm occupies each position equally.
            keys = list(methods)
            offset = j % len(keys)
            for k in keys[offset:]+keys[:offset]:
                fn = methods[k]
                begin = perf_counter_ns()
                for x in batches:
                    fn(x)
                micros = (perf_counter_ns()-begin)/1000/len(readings)
                samples[k].append(round(micros, 4))
        result[mode] = dict(median_us_per_world={k: median(x) for k, x in samples.items()},
                            samples_us_per_world=samples)
    if store.export() != model:
        raise AssertionError('A benchmark read changed the library')
    return result


if __name__ == '__main__':
    _, model, _, n, base = replay.read()
    readings = ex._panel(base, n)[1]
    print(json.dumps(benchmark(model, readings, repeats=12), indent=2, allow_nan=False))
