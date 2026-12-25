"""131. One bounded, inference-only evaluation of the sealed 129 and 130 exports."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import resource
import shutil
import time

import numpy as np

import assess131 as audit
import bridge131 as bridge
import frozen131 as frozen
import limits129 as limits


OUT = Path('runs/131-bridge')
LIMIT = 1680
TESTS = 87
SIGNATURE = '1e1a6ac4e4e99b9a39fd80190ee0f638415658baf9133467418bf8f7d3264378'


def validate(out, commit, start, tests):
    if (out != OUT or out.exists() or out.is_symlink() or out.parent.is_symlink()
            or not re.fullmatch('[0-9a-f]{40}', commit) or tests != TESTS):
        raise ValueError('Expected new run, pinned code and complete tests')
    if not 0 <= time.time()-start < LIMIT-90:
        raise TimeoutError('Invalid original start time')


def resources(start):
    gpu = frozen.net.torch.cuda
    return dict(elapsed_s=time.time()-start,
                host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                cuda_allocated_peak_bytes=gpu.max_memory_allocated(0),
                cuda_reserved_peak_bytes=gpu.max_memory_reserved(0))


def check(start, out):
    r = resources(start)
    if not 0 <= r['elapsed_s'] < LIMIT-60:
        raise TimeoutError('Evaluation time limit')
    if r['host_peak_bytes'] >= limits.HOST or r['cuda_reserved_peak_bytes'] > limits.GPU:
        raise MemoryError('Evaluation memory limit')
    if shutil.disk_usage(out).free < 8*2**20:
        raise OSError('Storage limit')
    return LIMIT-60-r['elapsed_s']


def projection(timings):
    if (set(timings) != set(bridge.PRACTICE)
            or any(not np.isfinite(t) or t <= 0 for t in timings.values())):
        raise ValueError('Invalid timing')
    return int(np.ceil(1.30*max(timings.values())*len(audit.FINAL)*audit.BATCHES+60))


def batch(split, i, table, predict, digest=None):
    return bridge.evaluate(bridge.episode(split, i), table, predict, bridge.MENU_BASE[split]+i, digest)


def smoke(start, out, record, table, predict):
    record['smoke_data'] = bridge.signature()
    if record['smoke_data'] != SIGNATURE:
        raise ValueError('Input fingerprint changed')
    record['parity'] = frozen.parity()
    check(start, out)
    batch('smoke', 0, table, predict)
    timings = {}
    for split in bridge.PRACTICE:
        check(start, out)
        t = time.perf_counter()
        rows = [batch(split, j, table, predict) for j in range(1, 4)]
        timings[split] = (time.perf_counter()-t)/len(rows)
        audit.summarize(rows, len(rows)*audit.BATCH)
    record.update(smoke_batch_s=timings, projected_s=projection(timings))
    if record['projected_s'] > check(start, out):
        raise TimeoutError('Smoke projection exceeds the remaining budget')


def run(out, commit, start, tests):
    validate(out, commit, start, tests)
    versions = limits.device()
    out.mkdir(parents=True)
    record = dict(commit=commit, versions=versions, tests=tests, stage='exports', test={}, timing={},
                  settings=dict(seeds=bridge.ROOTS, menu_root=bridge.world.SEEDS['smoke'],
                                menu_offsets=bridge.MENU_BASE, batch=audit.BATCH,
                                batches_per_stream=audit.BATCHES, limit_s=LIMIT, arms=audit.ARMS,
                                primary=audit.PRIMARY, new_links=bridge.world.GRAINS,
                                steps=bridge.world.HORIZON, table_sha256=bridge.TABLE_SHA,
                                graph=bridge.motion.world126.scope_flow.design.ORIGIN,
                                arithmetic='129 BF16 autocast, CPU integer design and forecasts'))

    def save(status='running'):
        record.update(status=status, resources=resources(start))
        limits.base._json(out/'partial.json', record)
        if status == 'complete':
            limits.base._json(out/'summary.json', record)

    try:
        check(start, out)
        save()
        record['exports'] = {name: frozen.verify(name) for name in frozen.NAMES}
        table = bridge.load_table()
        predict = frozen.Predict()
        record['stage'] = 'smoke'
        smoke(start, out, record, table, predict)
        save()
        for split in audit.FINAL:
            record.update(stage=split, completed_batches=0)
            rows, digest = [], sha256()
            t = time.perf_counter()
            meter = record['timing'][split] = {}
            for i in range(audit.BATCHES):
                check(start, out)
                rows.append(batch(split, i, table, predict, digest))
                record['completed_batches'] = i+1
                if (i+1) % 16 == 0:
                    frozen.train.sample_gpu(meter)
                    save()
            meter['seconds'] = time.perf_counter()-t
            result = audit.summarize(rows, audit.BATCH*audit.BATCHES)
            record['test'][split] = dict(result, digest=digest.hexdigest())
            save()
        record.update(stage='decision', decision=audit.decision(record['test']))
        check(start, out)
        record['stage'] = 'complete'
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
