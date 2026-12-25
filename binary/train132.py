"""132. Five decoder fits, one locked evaluation of all chooser/decoder pairs."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np

import assess132 as audit
import bridge131
import cross132
import frozen131
import limits132 as limits
import models132 as m


SIGNATURE = 'ab72cace818968838735613d5c625c72a4e3f437d118d7455e58f04b57683941'
TESTS = 118
PRACTICE = ('smoke', 'stress')


def settings():
    if tuple(m.SEEDS) != audit.SEEDS or tuple(k+'.pt' for k in audit.SEEDS) != limits.EXPORTS:
        raise ValueError('Decoder ordering changed')
    return dict(roots=m.ROOTS, weight_seeds=m.SEEDS, practice_seed_offset=100,
                architecture='network129.decoder', parameters=m.PARAMETERS,
                updates=m.STEPS, batch=m.BATCH, worlds_per_fit=m.STEPS*m.BATCH,
                peak_lr=m.old.PEAK['decoder'], warmup=m.old.WARM['decoder'],
                validation_every=m.CHECK, validation_batches=m.VAL_BATCHES,
                optimizer='FP32 AdamW, BF16 CUDA autocast, clip norm 1',
                table_sha256=bridge131.TABLE_SHA, graph=m.old.settings()['graph'],
                steps=m.world.HORIZON, new_links=m.world.GRAINS,
                test_batch=audit.BATCH, test_batches=audit.BATCHES,
                worlds_per_test=audit.BATCH*audit.BATCHES, arms=list(audit.ARMS),
                matrix_order=list(audit.NAMES), limit_s=limits.LIMIT, tests=TESTS)


def projection(timing):
    costs = [timing['update_s'], timing['validation_s'], *(timing[s] for s in PRACTICE)]
    if not all(math.isfinite(t) and t > 0 for t in costs):
        raise ValueError('Invalid measured time')
    fits = len(m.SEEDS)*(m.STEPS*costs[0]+math.ceil(m.STEPS/m.CHECK)*costs[1])
    tests = len(audit.FINAL)*audit.BATCHES*max(costs[2:])
    return math.ceil(1.30*(fits+tests)+600)


def batch(split, index, table, predict):
    if split not in PRACTICE+audit.FINAL or not 0 <= index < audit.BATCHES:
        raise ValueError('Invalid evaluation stream or index')
    h = sha256()
    e = m.episode(split, index, audit.BATCH)
    row = cross132.evaluate(e, table, predict, h)
    return row, h.hexdigest()


def benchmark(job, table):
    """Practice-only timing of one fit schedule and the full 54-arm evaluation."""
    model = m.construct('m1', practice=True)
    opt = m.old.optimizer(model, True)
    for i in range(3):
        job.check()
        m.update(model, opt, 'smoke', i)
    m.torch.cuda.synchronize()
    start = perf_counter()
    for i in range(3, 15):
        job.check()
        loss = m.update(model, opt, 'smoke', i)
    m.torch.cuda.synchronize()
    timing = dict(update_s=(perf_counter()-start)/12, last_loss=loss)
    t = perf_counter()
    m.validate(model, 'smoke')
    timing['validation_s'] = perf_counter()-t
    del opt
    model.zero_grad(set_to_none=True)
    m.old.cleanup()
    models = [model.requires_grad_(False).eval()]
    models.extend(m.construct(name, practice=True).requires_grad_(False).eval()
                  for name in audit.SEEDS[1:])
    predict = m.Predict(models)
    batch('smoke', 16, table, predict)
    for split in PRACTICE:
        rows = []
        t = perf_counter()
        for i in range(17, 20):
            job.check()
            rows.append(batch(split, i, table, predict)[0])
        timing[split] = (perf_counter()-t)/len(rows)
        audit.summarize(rows, len(rows)*audit.BATCH)
    return timing


def smoke(job, report, table):
    job.stage = 'smoke'
    if m.signature() != SIGNATURE:
        raise ValueError('Practice fingerprint changed')
    report.update(smoke_data=SIGNATURE, parity=frozen131.parity())
    job.partial(report)
    timing = benchmark(job, table)
    report.update(smoke=timing, projected_s=projection(timing))
    job.partial(report)
    if report['projected_s'] > job.remaining():
        raise TimeoutError('Projected work exceeds original budget')
    job.check()


def pack(rows, hashes):
    """Only compact metric columns and per-batch digests survive in a checkpoint."""
    data = {k: m.torch.from_numpy(np.concatenate([r[k] for r in rows])) for k in rows[0]}
    return dict(columns=data, hashes=hashes.copy())


def unpack(progress, split):
    if not progress:
        return [], []
    hashes = progress['hashes']
    if (progress['split'] != split or not 1 <= len(hashes) <= audit.BATCHES
            or any(len(bytes.fromhex(h)) != 32 for h in hashes)):
        raise ValueError('Inconsistent stream progress')
    row = {k: v.numpy() for k, v in progress['columns'].items()}
    if set(row) != set(audit.BOUNDS) or any(len(x) != len(hashes)*audit.BATCH for x in row.values()):
        raise ValueError('Incomplete evaluation checkpoint')
    return [row], hashes.copy()


def evaluate(job, report, progress, table, predict):
    for split in audit.FINAL:
        if split in report['test']:
            continue
        job.stage = 'test-'+split
        rows, hashes = unpack(progress, split)
        progress = None
        meter = report['timing'].setdefault(split, dict(seconds=0.))
        t = perf_counter()
        for i in range(len(hashes), audit.BATCHES):
            job.check()
            row, digest = batch(split, i, table, predict)
            rows.append(row)
            hashes.append(digest)
            if (i+1) % 16 == 0:
                m.old.sample_gpu(meter)
            if (i+1) % 64 == 0 or job.due() or i+1 == audit.BATCHES:
                meter['seconds'] += perf_counter()-t
                report['evaluation_progress'] = dict(split=split, batches=i+1)
                saved = dict(split=split, **pack(rows, hashes))
                job.save(dict(report=report, current=None, progress=saved))
                job.partial(report)
                del saved
                t = perf_counter()
        result = audit.summarize(rows, audit.BATCH*audit.BATCHES)
        result['digest'] = sha256(b''.join(bytes.fromhex(h) for h in hashes)).hexdigest()
        report['test'][split] = result
        job.save(dict(report=report, current=None))
        job.partial(report)
    if progress is not None:
        raise ValueError('Unexpected remaining evaluation state')
    report['decision'] = audit.decision(report['test'])
    job.stage = 'complete'
    job.finish(report)


def run(job):
    table = bridge131.load_table()
    if job.resume:
        state = job.load()
        report = state['report']
        if (report['settings'] != settings() or 'projected_s' not in report
                or report['smoke_data'] != SIGNATURE or m.signature() != SIGNATURE):
            raise ValueError('Run configuration changed')
    else:
        report = dict(settings=settings(), training={}, test={}, timing={})
        smoke(job, report, table)
        m.old.cleanup()
        state = dict(report=report, current=None)
        job.save(state)
    active = state.pop('current')
    progress = state.pop('progress', None)
    for name in audit.SEEDS:
        if 'sha256' in report['training'].get(name, {}):
            continue
        if progress is not None or report['test']:
            raise ValueError('Unsealed training at evaluation')
        m.fit(job, report, name, active)
        active = None
        m.old.cleanup()
    if active is not None or set(report['training']) != set(audit.SEEDS):
        raise ValueError('Inconsistent training checkpoint')
    job.stage = 'verify-exports'
    models = [m.restore(job, name, report['training'][name]) for name in audit.SEEDS]
    job.check()
    evaluate(job, report, progress, table, m.Predict(models))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with limits.Run(args.out, args.commit, args.resume) as job:
        run(job)
