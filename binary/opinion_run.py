"""Run experiment 004 from a checked pilot or a measured, bounded GPU plan."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import signal
import time

from night_run import (PUBLIC, RESERVE, WATCHDOG, CounterMax, _env, _resources,
                       arm)
from night_store import RUNS, checkpoint, lock, restore, write
from opinion_experiment import (FULL, SMALL, accumulate, blank, block, fingerprint,
                                summarize)


LIMIT = 9 * 3600
REPORT_SPACE = 64 * 1024
CHECKPOINT_SIZE = 8 * 1024**2
REFERENCE = Path(__file__).with_name('opinion-results') / 'cpu.json'


def settings(profile):
    if profile not in ('pilot', 'overnight'):
        raise ValueError('Invalid profile')
    pilot = profile == 'pilot'
    return dict(study='004', profile=profile, device='cpu' if pilot else 'cuda',
                size='tiny' if pilot else 'full', candidate_count=298 if pilot else 96190,
                episodes_per_seed=960 if pilot else 61440, blocks=2 if pilot else 640,
                base=499500 if pilot else 500000, stride=100, layout=list(FULL),
                phases=['train', 'dev', 'standard', 'stress'], offsets=[0, 10, 20, 30],
                smoke_base=499800, smoke_offsets=[0, 10, 20, 30, 40, 50],
                timing_base=499400 if pilot else 499900,
                limit_seconds=LIMIT, checkpoint_timeout_seconds=WATCHDOG)


def environment(cfg, expected):
    # Match the pinned checkout, memory cap, bank and software versions of 003.
    identity, torch = _env(cfg, expected)
    files = sorted(Path(__file__).resolve().parent.glob('opinion_*.py'))
    identity['opinion_code'] = fingerprint({p.name: sha256(p.read_bytes()).hexdigest()
                                            for p in files})
    identity['opinion_reference'] = sha256(REFERENCE.read_bytes()).hexdigest()
    return identity, torch


def clock():
    return dict(wall=time.time(), boot=time.clock_gettime(time.CLOCK_BOOTTIME))


def remaining(start):
    # BOOTTIME includes suspension. The saved wall deadline also survives reboot.
    now = clock()
    if now['wall'] < start['wall']:
        raise RuntimeError('Clock predates the original smoke stage')
    return LIMIT - max(now[k] - start[k] for k in ('wall', 'boot'))


def estimate(seconds, count):
    if not math.isfinite(seconds) or seconds <= 0 or count <= 0:
        raise ValueError('Invalid timing or block count')
    return math.ceil((1.15 * seconds + 0.5) * count)


def publish(out, name, obj):
    """Reserve 64 KiB for the operator report within the combined public limit."""
    size = len(json.dumps(obj, indent=2, allow_nan=False).encode()) + 1
    if name == 'summary.json':
        size += (out/'smoke.json').stat().st_size
    if size + REPORT_SPACE >= PUBLIC:
        raise ValueError('Public output would exceed the size limit')
    write(out/name, obj)


def check(start, torch):
    if remaining(start) <= RESERVE:
        raise TimeoutError('Deadline near. Preserving completed work.')
    _resources(torch)


def smoke(out, identity, torch, start):
    cfg = identity['settings']
    ref = json.loads(REFERENCE.read_text())
    def guard():
        check(start, torch)
    pilot, _ = block(cfg['smoke_base'], 120, SMALL, 'full', torch, True, guard)
    if fingerprint(pilot) != ref['digest'] or pilot['signatures'] != ref['search']:
        raise AssertionError('Experiment 004 smoke differs from its CPU reference')
    begin = time.perf_counter()
    timing, times = block(cfg['timing_base'], cfg['episodes_per_seed'], FULL,
                          cfg['size'], torch, False, guard)
    seconds = time.perf_counter() - begin
    projected = estimate(seconds, cfg['blocks'])
    fits = remaining(start) > projected + RESERVE
    prefixes = 120 * len(cfg['smoke_offsets']) * 8
    report = dict(identity=identity, status='ready' if fits else 'too_long',
                  smoke_digest=ref['digest'], parity_prefixes=prefixes,
                  cuda_cpu_prefixes=prefixes if torch is not None else 0,
                  timing_seconds=round(seconds, 4), timing_digest=fingerprint(timing),
                  phase_seconds={k: round(v, 4) for k, v in times.items()},
                  episodes_per_second=round(sum(FULL)*cfg['episodes_per_seed']/seconds, 2),
                  estimated_full_seconds=projected, resources=_resources(torch))
    publish(out, 'smoke.json', report)
    checkpoint(out/'plan.gz', dict(start=start, smoke=report))
    print('Smoke', report['status'], 'estimated full seconds', projected, flush=True)
    if not fits:
        raise TimeoutError('Estimate exceeds the nine-hour budget. Do not start.')
    return report


def _recover(out, cfg, key):
    progress, peaks = blank(), CounterMax()
    for i, path in enumerate(sorted(out.glob('block-*.gz'))):
        if i >= cfg['blocks'] or path.name != f'block-{i:04d}.gz':
            raise ValueError('Unexpected checkpoint sequence')
        saved = restore(path)
        if (saved['plan'] != key or saved['index'] != i
                or saved['data']['base'] != cfg['base'] + i*cfg['stride']):
            raise ValueError('Checkpoint does not match this run')
        accumulate(progress, saved['data'])
        peaks.include(saved['resources'])
    return progress, peaks


def full(out, identity, torch, resume=False):
    cfg = identity['settings']
    plan = restore(out/'plan.gz')
    start, report = plan['start'], plan['smoke']
    arm(remaining(start))
    if (report['status'] != 'ready' or report['identity'] != identity or
            report != json.loads((out/'smoke.json').read_text())):
        raise ValueError('Changed environment, missing clearance or different smoke report')
    key = fingerprint(plan)
    progress, peaks = _recover(out, cfg, key)
    peaks.include(report['resources'])
    done = progress['completed']
    if not resume and (done or (out/'summary.json').exists()):
        raise ValueError('Existing run requires explicit --resume')

    def save(status):
        summary = dict(status=status, identity=identity, plan=key, smoke=report['smoke_digest'],
                       estimate_seconds=report['estimated_full_seconds'],
                       elapsed_seconds=round(LIMIT-remaining(start), 2),
                       resources=peaks, **summarize(progress))
        publish(out, 'summary.json', summary)

    def guard():
        check(start, torch)

    if done == cfg['blocks']:
        save('complete')
        return
    projected = report['estimated_full_seconds'] * (cfg['blocks']-done) / cfg['blocks']
    if remaining(start) <= projected + RESERVE:
        save('insufficient_time')
        raise TimeoutError('Estimated remaining work exceeds original deadline')
    save('partial')
    try:
        for i in range(done, cfg['blocks']):
            guard()
            if shutil.disk_usage(out).free < 2**30:
                raise OSError('Less than one GiB of disk space free')
            result, times = block(cfg['base'] + i*cfg['stride'], cfg['episodes_per_seed'],
                                  FULL, cfg['size'], torch, False, guard)
            guard()
            resources = _resources(torch)
            payload = dict(plan=key, index=i, data=result, phase_seconds=times,
                           resources=resources)
            # At 640 blocks, even the uncompressed ceiling is below 5.4 GB.
            if len(json.dumps(payload, allow_nan=False).encode()) > CHECKPOINT_SIZE:
                raise ValueError('Checkpoint size limit reached')
            checkpoint(out/f'block-{i:04d}.gz', payload)
            accumulate(progress, result)
            peaks.include(resources)
            save('complete' if i+1 == cfg['blocks'] else 'partial')
            # A native call cannot extend the watchdog. Only a completed block
            # and matching public summary earn a new 25-minute window.
            arm(remaining(start))
            print('Completed block', i+1, 'of', cfg['blocks'], flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        save('stopped' if isinstance(exc, (KeyboardInterrupt, TimeoutError)) else 'failed')
        raise


def main():
    start = clock()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('pilot', 'overnight'), required=True)
    parser.add_argument('--stage', choices=('smoke', 'full'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = settings(args.profile)
    out = args.out.resolve()
    root = RUNS.resolve()
    if root.parent != RUNS.parent or out == root or not out.is_relative_to(root):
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
            identity, torch = environment(cfg, args.commit)
            if args.stage == 'smoke':
                smoke(out, identity, torch, start)
            else:
                full(out, identity, torch, args.resume)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
