"""Recreate the 010 development panel and time a single standalone CPU model."""
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np

import world_cli
import world_experiment as study
import world_model as wm


BASES = [1198100, 1198200]
WORLDS = 128
DATA = Path(__file__).with_name('world-results')


def benchmark(fn):
    samples = []
    for _ in range(101):
        start = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns()-start)
    return dict(median=int(np.median(samples)), p95=int(np.percentile(samples, 95)))


def main():
    progress, timings = study.blank(), []
    for base in BASES:
        start = time.perf_counter()
        record, phases = study.block(base, WORLDS)
        timings.append(dict(wall=time.perf_counter()-start, fit_64=phases['fit_64'],
                            inference_64=phases['inference_64']))
        if base == BASES[0]:
            first = record['model']
        study.accumulate(progress, record)
    panel = study.draw(BASES[0], WORLDS)
    x, y = world_cli.transitions(json.loads((DATA/'observations.json').read_text()))
    np.testing.assert_array_equal(x, panel['train'][:1, :, :64])
    np.testing.assert_array_equal(y, study._at(panel['truth'][:1], x))
    model = wm.fit(x, y)
    if (json.loads(wm.dumps(model)) != first or
            wm.dumps(model) != wm.dumps(wm.load(DATA/'model.json'))):
        raise ValueError('Different fitted model')
    times = dict(fit=benchmark(lambda: wm.fit(x, y)),
                 predict_one=benchmark(lambda: wm.infer(model, 7, 2, 1)))
    q = panel['audit'][:1]
    score = study.score(study._at(panel['truth'][:1], q), wm.predict(model, q), 256)
    summary = study.summarize(progress)
    result = dict(bases=BASES, worlds_per_block=WORLDS,
                  versions=dict(python=platform.python_version(), numpy=np.__version__),
                  cpu_block_seconds=timings,
                  peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  example=dict(accuracy_counts=score, timing_ns_101_repetitions=times),
                  **{k: summary[k] for k in ('block_digests', 'rates', 'paired')})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
