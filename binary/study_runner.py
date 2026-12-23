"""Run one study under a shared GPU lock with restartable, time-limited blocks."""
import argparse
import json
from pathlib import Path
import shutil
import signal

from trio_run import environment as previous_environment
from glide_experiment import fingerprint
from glide_run import clock
from inquiry_run import LIMIT, check, check_model, export_model, remaining, timing_summary
from night_run import CounterMax, RESERVE, _resources, arm, estimate
from night_store import RUNS, checkpoint, lock, restore
from world_run import CHECKPOINT_SIZE, check_device, failure_status, live, publish
from study_review import clearance, verify


def environment(suite, cfg, commit):
    identity, torch = previous_environment(cfg, commit)
    identity.update(suite_code=suite.source_hash(),
                    suite_reference=fingerprint(json.loads(suite.reference.read_text())))
    return identity, torch


def smoke(suite, out, identity, torch, start):
    cfg = identity['settings']
    study = cfg['study']
    check_device(cfg, torch)
    live(out, cfg, start, 'smoke', 'checking')
    guard = lambda: check(start, torch)
    trial = suite.block(study, cfg['smoke_base'], cfg['smoke_machines'], torch, True, guard)
    ref = json.loads(suite.reference.read_text())[study]
    if trial['comparisons'] != ref['comparisons'] or trial['fixture'] != ref['digest']:
        raise ValueError('Smoke count or fixture mismatch')
    timed = suite.block(study, cfg['timing_base'], cfg['machines'], torch, False, guard)
    sample = timed['timing']
    elapsed = sample['wall_seconds']
    projection = estimate(elapsed, cfg['blocks'])
    status = 'ready' if projection + RESERVE < remaining(start) else 'too_long'
    report = dict(status=status, identity=identity, smoke_digest=trial['fixture'],
                  parity_comparisons=trial['comparisons'], resources=_resources(torch),
                  cuda_cpu_comparisons=trial['comparisons'] if torch is not None else 0,
                  timing_digest=timed['fixture'], timing_seconds=elapsed,
                  phase_seconds=sample['phase_seconds'], estimated_full_seconds=projection,
                  machines_per_second=round(cfg['machines']/elapsed, 3))
    publish(out, 'smoke.json', report)
    live(out, cfg, start, 'smoke', status, report)
    print(study, status, 'projected seconds', projection, flush=True)
    if status != 'ready':
        raise TimeoutError('Estimated work exceeds budget')
    clearance(suite, identity, report)
    checkpoint(out/'plan.gz', dict(start=start, smoke=report))


def validate_block(suite, item, cfg, i, key, sizes):
    row = item['data']
    study, n = cfg['study'], cfg['machines']
    if (item['plan'] != key or item['index'] != i or row['study'] != study
            or row['base'] != cfg['base']+cfg['stride']*i or row['n'] != n
            or row['comparisons'] != n*suite.costs(study) or (sizes and sizes != row['sizes'])):
        raise ValueError('Wrong checkpoint, trial count or denominator')
    suite.decode(study, row['scores'], row['sizes'])
    check_model(row['model'])


def full(suite, out, identity, torch, resume=False):
    cfg = identity['settings']
    study, n = cfg['study'], cfg['machines']
    check_device(cfg, torch)
    plan = restore(out/'plan.gz')
    start, report = plan['start'], plan['smoke']
    if report != json.loads((out/'smoke.json').read_text()):
        raise ValueError('Smoke changed after clearance')
    clearance(suite, identity, report)
    key = fingerprint(plan)
    peaks = CounterMax()
    peaks.include(report['resources'])
    rows = []
    if not resume and ((out/'summary.json').exists() or any(out.glob('block-*.gz'))):
        raise FileExistsError('Existing job needs explicit resume')
    for i, path in enumerate(sorted(out.glob('block-*.gz'))):
        if i >= cfg['blocks'] or path.name != f'block-{i:04d}.gz':
            raise ValueError('Unexpected checkpoint sequence')
        item = restore(path)
        validate_block(suite, item, cfg, i, key, rows[0]['sizes'] if rows else None)
        rows.append(item['data'])
        peaks.include(item['resources'])
    if not rows and (out/'model.json').exists():
        raise ValueError('No first checkpoint for existing model')
    model_digest = export_model(out, rows[0]['model']) if rows else None

    def save(status):
        elapsed = round(LIMIT-remaining(start), 6)
        scores = [r['scores'] for r in rows]
        sizes = rows[0]['sizes'] if rows else []
        fixtures = [r['fixture'] for r in rows]
        obj = dict(status=status, identity=identity, plan=key, smoke=report['smoke_digest'],
                   estimate_seconds=report['estimated_full_seconds'], resources=peaks,
                   completed=len(rows), model_digest=model_digest, elapsed_seconds=elapsed,
                   timing=timing_summary([r['timing'] for r in rows], n, elapsed),
                   score_columns=suite.columns(study), block_scores=scores, denominators=sizes,
                   block_digests=fixtures, digest=fingerprint(fixtures),
                   **suite.aggregate(study, scores, sizes))
        publish(out, 'summary.json', obj)
        live(out, cfg, start, 'full', 'running' if status == 'partial' else status, report, obj)

    if len(rows) == cfg['blocks']:
        save('complete')
        return
    save('partial')
    try:
        if report['estimated_full_seconds']*(1-len(rows)/cfg['blocks'])+RESERVE >= remaining(start):
            raise TimeoutError('Insufficient time on the original deadline')
        for i in range(len(rows), cfg['blocks']):
            check(start, torch)
            if shutil.disk_usage(out).free < 2**30:
                raise OSError('Less than one GiB free')
            base = cfg['base']+cfg['stride']*i
            data = suite.block(study, base, n, torch, False, lambda: check(start, torch))
            peaks.include(_resources(torch))
            item = dict(plan=key, index=i, data=data, resources=peaks)
            validate_block(suite, item, cfg, i, key, rows[0]['sizes'] if rows else None)
            if len(json.dumps(item, allow_nan=False).encode()) > CHECKPOINT_SIZE:
                raise ValueError('Oversize checkpoint')
            checkpoint(out/f'block-{i:04d}.gz', item)
            if i == 0:
                model_digest = export_model(out, data['model'])
            rows.append(data)
            save('complete' if len(rows) == cfg['blocks'] else 'partial')
            arm(remaining(start))
            print(study, 'completed', len(rows), 'of', cfg['blocks'], flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        save(failure_status(exc))
        raise


def main(suite):
    start = clock()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=suite.studies, required=True)
    parser.add_argument('--profile', choices=('pilot', 'overnight'), required=True)
    parser.add_argument('--stage', choices=('smoke', 'full', 'review'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--peer', action='store_true', help='Second independent reviewer')
    args = parser.parse_args()
    if args.peer and args.stage != 'review':
        parser.error('--peer is a review option')
    if args.stage == 'review':
        if args.resume or (args.profile == 'overnight' and not args.commit):
            parser.error('Review the pinned checkout without --resume')
        info = verify(suite, args.out, study=args.study, commit=args.commit, peer=args.peer)
        if info['profile'] != args.profile:
            parser.error('Wrong review profile')
        print(json.dumps(info, sort_keys=True))
        return
    out = args.out.resolve()
    cfg = suite.settings(args.study, args.profile)
    if RUNS.resolve() != RUNS or out == RUNS or not out.is_relative_to(RUNS):
        parser.error('Use a new directory under project runs/')
    if args.resume and args.stage != 'full':
        parser.error('Only full jobs can resume')

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, interrupt)
    arm(remaining(start))
    try:
        with lock(out, RUNS/'.night-gpu.lock' if cfg['device'] == 'cuda' else None):
            if args.stage == 'smoke' and any(out.iterdir()):
                raise FileExistsError('Smoke needs a fresh directory')
            if args.stage == 'full':
                arm(remaining(restore(out/'plan.gz')['start']))
            try:
                identity, torch = environment(suite, cfg, args.commit)
                if args.stage == 'smoke':
                    smoke(suite, out, identity, torch, start)
                else:
                    full(suite, out, identity, torch, args.resume)
            except (Exception, KeyboardInterrupt) as exc:
                if args.stage == 'smoke':
                    live(out, cfg, start, 'smoke', failure_status(exc))
                raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
