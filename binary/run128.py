"""128. One bounded evaluation of the existing local exports. No training."""
import argparse
from pathlib import Path
import re
import resource
import shutil
import time

import numpy as np

import assess128 as audit
import frozen128 as frozen
import hybrid128 as h
import limits126 as limits


OUT = Path('runs/128-hybrid')
LIMIT = 1500
SIGNATURE = 'ed78d6e84da801be5a3ed88503c8ce2ad75ba5e7eb4ad7b4dfe680d43773b172'
TESTS = 51


def projection(seconds):
    """Two complete, timed smoke minibatches. Use the slower one for both streams."""
    if len(seconds) != 2 or not all(np.isfinite(t) and t > 0 for t in seconds):
        raise ValueError('Invalid smoke timing')
    return int(np.ceil(1.30*max(seconds)*len(h.FINAL)*h.BATCHES+60))


def resources(start):
    cuda = frozen.net.torch.cuda
    return dict(elapsed_s=time.time()-start,
                host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                cuda_reserved_peak_bytes=cuda.max_memory_reserved(0),
                cuda_allocated_peak_bytes=cuda.max_memory_allocated(0))


def check(start, out):
    record = resources(start)
    if not 0 <= record['elapsed_s'] < LIMIT-60:
        raise TimeoutError('Evaluation time budget')
    if (record['host_peak_bytes'] >= limits.HOST
            or record['cuda_reserved_peak_bytes'] > limits.GPU):
        raise MemoryError('Evaluation memory guard')
    if shutil.disk_usage(out).free < 8*2**20:
        raise OSError('Insufficient storage')
    return LIMIT-60-record['elapsed_s']


def validate(out, commit, start, tests):
    if (out != OUT or out.is_symlink() or out.parent.is_symlink() or out.exists()
            or not re.fullmatch('[0-9a-f]{40}', commit) or tests != TESTS):
        raise ValueError('Expected a new run, pinned code and all tests')
    if not 0 <= time.time()-start < LIMIT-90:
        raise TimeoutError('Invalid original start')


class Predict:
    def __init__(self):
        self.models = {n: frozen.load(n, 'cuda') for n in h.MODELS}
        self.reset()

    def reset(self):
        self.cost = {n: dict(calls=0, seconds=0.) for n in self.models}

    def __call__(self, name, data):
        t = time.perf_counter()
        result = frozen.infer(self.models[name], data, 'cuda')
        # infer returns a NumPy array, so the transfer has completed.
        self.cost[name]['seconds'] += time.perf_counter()-t
        self.cost[name]['calls'] += 1
        return result


def run(out, commit, start, tests):
    validate(out, commit, start, tests)
    versions = limits.device()
    if versions['numpy'] != '2.3.5':
        raise ValueError('Different generator version')
    out.mkdir(parents=True)
    record = dict(commit=commit, versions=versions, tests=tests,
                  settings=dict(seeds=h.SEEDS, batch=h.BATCH, batches_per_stream=h.BATCHES,
                                questions=h.INPUTS, graph=h.world.scope_flow.design.ORIGIN,
                                arithmetic='CUDA BF16 autocast, CPU NumPy constraint solver',
                                primary_controls=list(audit.PRIMARY), limit_s=LIMIT),
                  stage='exports', test={}, timing={})

    def save(status='running'):
        record.update(status=status, resources=resources(start))
        limits._json(out/'partial.json', record)
        if status == 'complete':
            limits._json(out/'summary.json', record)

    try:
        check(start, out)
        save()
        record['exports'] = {n: frozen.verify(n) for n in h.MODELS}
        record['stage'] = 'smoke'
        record['smoke_data'] = h.signature()
        if record['smoke_data'] != SIGNATURE:
            raise ValueError('Input fingerprint changed')
        record['parity_max_abs'] = frozen.parity()
        predict = Predict()
        check(start, out)
        h.evaluate(h.episode('smoke', 0), predict)
        elapsed = []
        for split in ('smoke', 'smoke_region'):
            t = time.perf_counter()
            row = h.evaluate(h.episode(split, 1), predict)
            audit.summarize([row], h.BATCH)
            elapsed.append(time.perf_counter()-t)
        record.update(smoke_batch_s=elapsed, projected_s=projection(elapsed))
        save()
        if record['projected_s'] > check(start, out):
            raise TimeoutError('Smoke projection exceeds available time')
        for split in h.FINAL:
            record.update(stage=split, completed_batches=0)
            rows = []
            predict.reset()
            t = time.perf_counter()
            for i in range(h.BATCHES):
                check(start, out)
                rows.append(h.evaluate(h.episode(split, i), predict))
                record['completed_batches'] = i+1
                if (i+1) % 8 == 0:
                    save()
            record['test'][split] = audit.summarize(rows, h.BATCH*h.BATCHES)
            record['timing'][split] = dict(seconds=time.perf_counter()-t, inference=predict.cost)
            save()
        record.update(stage='decision', decision=audit.decision(record['test']))
        check(start, out)
        save('complete')
    except BaseException as exc:
        record['stop_reason'] = type(exc).__name__
        save('stopped')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--tests', type=int, required=True)
    run(**vars(parser.parse_args()))
