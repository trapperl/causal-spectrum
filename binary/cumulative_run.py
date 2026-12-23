"""Experiment 025. Checkpoint complete independent cumulative training sequences."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import signal
import time

from night_run import (CAP, RESERVE, WATCHDOG, CounterMax, _resources, arm, estimate)
from night_store import RUNS, checkpoint, lock, restore
from world_run import CHECKPOINT_SIZE, check_device, failure_status, live, publish, timing_sample
from glide_run import clock
from inquiry_run import (LIMIT, PHASES, check, check_model, export_model, remaining,
                         timing_summary)
from scientist_run import environment as scientist_environment
from cumulative_verify import REFERENCE, STUDIES, check_clearance, denominators, matches
from cumulative_experiment import accumulate, blank, block, fingerprint, summarize


BLOCKS = 16
MACHINES = 256


def settings(study, profile):
    if study not in STUDIES or profile not in ('pilot', 'overnight'):
        raise ValueError('Unknown study or run profile')
    main = 2_700_000
    pilot = profile == 'pilot'
    return dict(study=study, profile=profile, device='cpu' if pilot else 'cuda',
                training_device='cpu',
                blocks=2 if pilot else BLOCKS, machines=32 if pilot else MACHINES,
                base=main - 500 if pilot else main, stride=100, smoke_base=2699800,
                smoke_machines=16, timing_base=main - (600 if pilot else 100),
                limit_seconds=LIMIT, checkpoint_timeout_seconds=WATCHDOG,
                cuda_allocator_bytes=CAP)


def environment(cfg, expected):
    # 024 already pins the shared modules, checkout, CUDA device and versions.
    identity, torch = scientist_environment(cfg, expected)
    root = Path(__file__).resolve().parent
    identity['cumulative_code'] = fingerprint({
        p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('cumulative_*.py'))})
    identity['cumulative_reference'] = sha256(REFERENCE.read_bytes()).hexdigest()
    return identity, torch


def timed_block(cfg, base, torch, guard):
    """Time one whole training sequence, including all its evaluation steps."""
    if torch is not None:
        torch.cuda.synchronize()
    begin, cpu = time.perf_counter(), time.process_time()
    record, times = block(cfg['study'], base, cfg['machines'], torch, False, guard)
    if torch is not None:
        torch.cuda.synchronize()
    sample = timing_sample(times, time.perf_counter()-begin, time.process_time()-cpu)
    guard()
    if not matches(record, cfg['study'], base, cfg['machines']):
        raise ValueError('Wrong block seed, size or comparison count')
    if times.keys() != PHASES:
        raise ValueError('Block lacks the expected timing phases')
    check_model(record.get('model'))
    return record, sample, denominators(record)


def smoke(out, identity, torch, start):
    cfg = identity['settings']
    live(out, cfg, start, 'smoke', 'checking')
    try:
        report = measure(out, identity, torch, start)
    except (Exception, KeyboardInterrupt) as exc:
        live(out, cfg, start, 'smoke', failure_status(exc))
        raise
    live(out, cfg, start, 'smoke', report['status'], report)
    print(cfg['study'], 'smoke', report['status'], 'estimated full seconds',
          report['estimated_full_seconds'], flush=True)
    if report['status'] != 'ready':
        raise TimeoutError('Estimate exceeds the 90-minute budget. Do not start.')
    return report


def measure(out, identity, torch, start):
    cfg = identity['settings']
    check_device(cfg, torch)
    ref = json.loads(REFERENCE.read_text())

    def guard():
        check(start, torch)

    cpu_start = time.process_time()
    guard()
    pilot, _ = block(cfg['study'], cfg['smoke_base'], cfg['smoke_machines'], torch, True, guard)
    count = pilot['comparisons']
    if (not matches(pilot, cfg['study'], cfg['smoke_base'], cfg['smoke_machines'])
            or count <= 0 or count != ref['comparisons'][cfg['study']]
            or fingerprint(pilot['core']) != ref['digest']):
        raise AssertionError('Experiment 025 smoke differs from its CPU reference')
    denominators(pilot)
    check_model(pilot['model'])
    if torch is not None:
        torch.cuda.synchronize()
    guard()
    parity = dict(cuda_cpu_comparisons=count if torch is not None else 0,
                  parity_comparisons=count, smoke_digest=ref['digest'])
    live(out, cfg, start, 'smoke', 'timing', parity)
    timing, sample, _ = timed_block(cfg, cfg['timing_base'], torch, guard)
    seconds = sample['wall_seconds']
    projected = estimate(seconds, cfg['blocks'])
    fits = remaining(start) > projected + RESERVE
    report = dict(status='ready' if fits else 'too_long', identity=identity, **parity,
                  timing_digest=fingerprint(timing['core']), timing_seconds=sample['wall_seconds'],
                  timing_cpu_seconds=sample['cpu_seconds'], phase_seconds=sample['phase_seconds'],
                  elapsed_seconds=round(LIMIT-remaining(start), 6),
                  process_cpu_seconds=round(time.process_time()-cpu_start, 6),
                  machines_per_second=round(cfg['machines']/seconds, 3),
                  estimated_full_seconds=projected, resources=_resources(torch))
    publish(out, 'smoke.json', report)
    checkpoint(out/'plan.gz', dict(start=start, smoke=report))
    return report


def recover(out, cfg, key):
    progress, peaks = blank(), CounterMax()
    samples, sizes, first_model = [], [], None
    for i, path in enumerate(sorted(out.glob('block-*.gz'))):
        if i >= cfg['blocks'] or path.name != f'block-{i:04d}.gz':
            raise ValueError('Unexpected checkpoint sequence')
        saved = restore(path)
        base = cfg['base'] + i*cfg['stride']
        if (saved['plan'] != key or type(saved['index']) is not int or saved['index'] != i
                or not matches(saved['data'], cfg['study'], base, cfg['machines'])):
            raise ValueError('Checkpoint does not match this plan')
        if i == 0:
            first_model = saved['data']['model']
        check_model(saved['data']['model'])
        samples.append(saved['timing'])
        counts = denominators(saved['data'])
        if sizes and counts != sizes[0]:
            raise ValueError('Inconsistent checkpoint denominators')
        sizes.append(counts)
        accumulate(progress, saved['data'])
        peaks.include(saved['resources'])
    return progress, peaks, samples, sizes, first_model


def full(out, identity, torch, resume=False):
    cfg = identity['settings']
    check_device(cfg, torch)
    plan = restore(out/'plan.gz')
    start, report = plan['start'], plan['smoke']
    arm(remaining(start))
    if report != json.loads((out/'smoke.json').read_text()):
        raise ValueError('Different environment, missing clearance or changed smoke report')
    check_clearance(identity, report)
    key = fingerprint(plan)
    progress, peaks, samples, sizes, first_model = recover(out, cfg, key)
    peaks.include(report['resources'])
    done = progress['completed']
    if not resume and (done or (out/'summary.json').exists()):
        raise ValueError('Existing run requires explicit --resume')
    if not done and (out/'model.json').exists():
        raise ValueError('Model exists without a first checkpoint')
    model_digest = export_model(out, first_model) if done else None

    def save(status):
        elapsed = round(LIMIT-remaining(start), 6)
        summary = dict(status=status, identity=identity, plan=key, smoke=report['smoke_digest'],
                       estimate_seconds=report['estimated_full_seconds'],
                       elapsed_seconds=elapsed, model_digest=model_digest,
                       timing=timing_summary(samples, cfg['machines'], elapsed),
                       block_denominators=sizes,
                       resources=peaks, **summarize(progress))
        publish(out, 'summary.json', summary)
        live(out, cfg, start, 'full', 'running' if status == 'partial' else status,
             report, summary)

    def guard():
        check(start, torch)

    if done == cfg['blocks']:
        save('complete')
        return
    projected = report['estimated_full_seconds'] * (cfg['blocks']-done) / cfg['blocks']
    if remaining(start) <= projected + RESERVE:
        save('insufficient_time')
        raise TimeoutError('Estimated remaining work exceeds original deadline')
    # Even a hard termination in a native call leaves the last public summary.
    save('partial')
    try:
        for i in range(done, cfg['blocks']):
            guard()
            if shutil.disk_usage(out).free < 2**30:
                raise OSError('Less than one GiB free')
            base = cfg['base'] + i*cfg['stride']
            result, sample, counts = timed_block(cfg, base, torch, guard)
            peaks.include(_resources(torch))
            if sizes and counts != sizes[0]:
                raise ValueError('Denominators changed between blocks')
            payload = dict(plan=key, index=i, data=result, timing=sample, resources=peaks)
            if len(json.dumps(payload, allow_nan=False).encode()) > CHECKPOINT_SIZE:
                raise ValueError('Local checkpoint size limit reached')
            checkpoint(out/f'block-{i:04d}.gz', payload)
            if i == 0:
                model_digest = export_model(out, result['model'])
            accumulate(progress, result)
            samples.append(sample)
            sizes.append(counts)
            save('complete' if i+1 == cfg['blocks'] else 'partial')
            # Only a completed block and atomic summary reset the watchdog.
            arm(remaining(start))
            print(cfg['study'], 'completed block', i+1, 'of', cfg['blocks'], flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        save(failure_status(exc))
        raise


def main():
    start = clock()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=STUDIES, required=True)
    parser.add_argument('--profile', choices=('pilot', 'overnight'), required=True)
    parser.add_argument('--stage', choices=('smoke', 'full'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = settings(args.study, args.profile)
    out = args.out.resolve()
    if RUNS.resolve() != RUNS or out == RUNS or not out.is_relative_to(RUNS):
        parser.error('Use a dedicated folder under project runs/')
    if args.resume and args.stage != 'full':
        parser.error('--resume requires --stage full')

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, interrupt)
    arm(remaining(start))
    try:
        with lock(out, RUNS/'.night-gpu.lock' if cfg['device'] == 'cuda' else None):
            if args.stage == 'smoke':
                if any(out.iterdir()):
                    raise FileExistsError('Smoke requires an empty output folder')
            else:
                arm(remaining(restore(out/'plan.gz')['start']))
            try:
                identity, torch = environment(cfg, args.commit)
            except (Exception, KeyboardInterrupt) as exc:
                if args.stage == 'smoke':
                    live(out, cfg, start, 'smoke', failure_status(exc))
                raise
            if args.stage == 'smoke':
                smoke(out, identity, torch, start)
            else:
                full(out, identity, torch, args.resume)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
