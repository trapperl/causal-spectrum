"""Time the world model study and checkpoint each independent block."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import signal
import time

from night_run import (CAP, LIMIT, PUBLIC, RESERVE, WATCHDOG, CounterMax, _env,
                       _resources, arm, estimate)
from night_store import RUNS, checkpoint, lock, restore, write
from world_experiment import COMPARISONS, accumulate, blank, block, fingerprint, summarize


BLOCKS = 64
MACHINES = 128
CHECKPOINT_SIZE = 8 * 1024**2
REPORT_SPACE = 64 * 1024
REFERENCE = Path(__file__).with_name('world-results') / 'cpu.json'


def settings(profile):
    if profile not in ('pilot', 'overnight'):
        raise ValueError('Unknown run profile')
    pilot = profile == 'pilot'
    return dict(study='010', profile=profile, device='cpu' if pilot else 'cuda',
                blocks=2 if pilot else BLOCKS, machines=8 if pilot else MACHINES,
                base=1199500 if pilot else 1_200_000, stride=100, smoke_base=1199800,
                smoke_machines=4, timing_base=1199400 if pilot else 1199900,
                limit_seconds=LIMIT, checkpoint_timeout_seconds=WATCHDOG,
                cuda_allocator_bytes=CAP)


def environment(cfg, expected):
    # Reuse the 003 checkout, version and CUDA checks. Pin all study modules
    # and the CPU reference in the local plan across process restarts.
    identity, torch = _env(cfg, expected)
    root = Path(__file__).resolve().parent
    sources = sorted(root.glob('world_*.py'))
    identity['world_code'] = fingerprint({
        p.name: sha256(p.read_bytes()).hexdigest() for p in sources})
    identity['world_reference'] = sha256(REFERENCE.read_bytes()).hexdigest()
    return identity, torch


def clock():
    return dict(wall=time.time(), boot=time.clock_gettime(time.CLOCK_BOOTTIME))


def remaining(start):
    # Keep both the original wall deadline and a clock that counts suspension.
    now = clock()
    if now['wall'] < start['wall']:
        raise RuntimeError('Clock predates the smoke stage')
    return LIMIT - max(now[k] - start[k] for k in ('wall', 'boot'))


def publish(out, name, obj):
    size = len(json.dumps(obj, indent=2, allow_nan=False).encode()) + 1
    for other in ('smoke.json', 'model.json', 'summary.json'):
        if other != name and (out/other).exists():
            size += (out/other).stat().st_size
    if size + REPORT_SPACE >= PUBLIC:
        raise ValueError('Public output size limit reached')
    write(out/name, obj)


def export_model(out, model):
    """Keep the first trained model, including after a crash between writes."""
    if not isinstance(model, dict) or not model:
        raise ValueError('Missing trained model')
    path = out/'model.json'
    digest = fingerprint(model)
    if path.exists():
        if path.stat().st_size >= PUBLIC or fingerprint(json.loads(path.read_text())) != digest:
            raise ValueError('Saved model differs from the first checkpoint')
    else:
        publish(out, 'model.json', model)
    return digest


def timing_sample(phases, wall, cpu):
    if (not phases or any(not math.isfinite(t) or t < 0 for t in (*phases.values(), wall, cpu))
            or wall <= 0):
        raise ValueError('Invalid block timing sample')
    return dict(phase_seconds={k: round(v, 9) for k, v in phases.items()},
                wall_seconds=round(wall, 9), cpu_seconds=round(cpu, 9))


def timing_summary(samples, machines, elapsed):
    """Time completed blocks only. End-to-end throughput also includes smoke and pauses."""
    phases = [s['phase_seconds'] for s in samples]
    wall = [s['wall_seconds'] for s in samples]
    cpu = [s['cpu_seconds'] for s in samples]
    seconds = math.fsum(wall)
    blocks = len(samples)
    n = blocks * machines
    totals = {k: round(math.fsum(p[k] for p in phases), 9) for k in phases[0]} if phases else {}
    fits = [v for name, v in totals.items() if name.startswith('fit_')]
    inference = [v for name, v in totals.items() if name.startswith('inference_')]
    return dict(blocks=blocks, machines=n, block_phase_seconds=phases,
                block_wall_seconds=wall, block_cpu_seconds=cpu,
                compute_seconds=round(seconds, 9), process_cpu_seconds=round(math.fsum(cpu), 9),
                model_fits=len(fits)*n, fit_seconds=round(math.fsum(fits), 9),
                inference_seconds=round(math.fsum(inference), 9),
                phase_seconds=totals,
                phase_seconds_per_block={k: round(v/blocks, 9) for k, v in totals.items()},
                phase_seconds_per_machine={k: round(v/n, 12) for k, v in totals.items()},
                machines_per_second=round(n/seconds, 6) if seconds else None,
                elapsed_machines_per_second=round(n/elapsed, 6) if elapsed > 0 and n else None)


def live(out, cfg, start, phase, status, report=None, summary=None):
    """Local, atomic snapshot. Smoke and timing machines never enter the totals."""
    report = report or {}
    summary = summary or {}
    timing = {k: v for k, v in summary.get('timing', {}).items() if not k.startswith('block_')}
    snapshot = dict(study=cfg['study'], profile=cfg['profile'], device=cfg['device'],
                    phase=phase, status=status, completed=summary.get('completed', 0),
                    blocks=cfg['blocks'], machines_per_block=cfg['machines'],
                    updated_at=time.time(), elapsed_seconds=round(LIMIT-remaining(start), 2),
                    estimated_full_seconds=report.get('estimated_full_seconds'),
                    timing=timing, machines_per_second=timing.get('machines_per_second')
                    if phase == 'full' else report.get('machines_per_second'),
                    cuda_cpu_comparisons=report.get('cuda_cpu_comparisons', 0),
                    resources=summary.get('resources', report.get('resources', {})),
                    totals=summary.get('totals', {}), rates=summary.get('rates', {}),
                    paired=summary.get('paired', {}))
    write(out/'live.json', snapshot)


def failure_status(exc):
    return 'stopped' if isinstance(exc, (KeyboardInterrupt, TimeoutError)) else 'failed'


def check(start, torch):
    if remaining(start) <= RESERVE:
        raise TimeoutError('Deadline near. Keeping completed blocks.')
    _resources(torch)


def check_device(cfg, torch):
    if (cfg['device'] == 'cuda') != (torch is not None):
        raise ValueError('Run device differs from profile')


def smoke(out, identity, torch, start):
    cfg = identity['settings']
    live(out, cfg, start, 'smoke', 'checking')
    try:
        report = measure(out, identity, torch, start)
    except (Exception, KeyboardInterrupt) as exc:
        live(out, cfg, start, 'smoke', failure_status(exc))
        raise
    live(out, cfg, start, 'smoke', report['status'], report)
    print('Smoke', report['status'], 'estimated full seconds',
          report['estimated_full_seconds'], flush=True)
    if report['status'] != 'ready':
        raise TimeoutError('Estimate exceeds the eight-hour budget. Do not start.')
    return report


def measure(out, identity, torch, start):
    cfg = identity['settings']
    check_device(cfg, torch)
    ref = json.loads(REFERENCE.read_text())

    def guard():
        check(start, torch)

    cpu_start = time.process_time()
    guard()
    pilot, _ = block(cfg['smoke_base'], cfg['smoke_machines'], torch, True, guard)
    count = pilot['comparisons']
    if (pilot['base'] != cfg['smoke_base'] or count <= 0
            or count != COMPARISONS * cfg['smoke_machines']
            or count != ref['comparisons'] or fingerprint(pilot) != ref['digest']):
        raise AssertionError('Experiment 010 smoke differs from its CPU reference')
    if torch is not None:
        torch.cuda.synchronize()
    guard()
    parity = dict(cuda_cpu_comparisons=count if torch is not None else 0,
                  parity_comparisons=count, smoke_digest=ref['digest'])
    live(out, cfg, start, 'smoke', 'timing', parity)
    cpu_begin = time.process_time()
    begin = time.perf_counter()
    timing, times = block(cfg['timing_base'], cfg['machines'], torch, False, guard)
    if torch is not None:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    sample = timing_sample(times, seconds, time.process_time()-cpu_begin)
    if timing['base'] != cfg['timing_base'] or timing['comparisons'] != COMPARISONS * cfg['machines']:
        raise ValueError('Wrong timing block seed or size')
    projected = estimate(seconds, cfg['blocks'])
    fits = remaining(start) > projected + RESERVE
    report = dict(status='ready' if fits else 'too_long', identity=identity, **parity,
                  timing_digest=fingerprint(timing), timing_seconds=sample['wall_seconds'],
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
    samples, first_model = [], None
    for i, path in enumerate(sorted(out.glob('block-*.gz'))):
        if i >= cfg['blocks'] or path.name != f'block-{i:04d}.gz':
            raise ValueError('Unexpected checkpoint sequence')
        saved = restore(path)
        if (saved['plan'] != key or saved['index'] != i
                or saved['data']['base'] != cfg['base'] + i*cfg['stride']
                or saved['data']['comparisons'] != COMPARISONS * cfg['machines']):
            raise ValueError('Checkpoint does not match this plan')
        if i == 0:
            first_model = saved['data']['model']
        samples.append(saved['timing'])
        accumulate(progress, saved['data'])
        peaks.include(saved['resources'])
    return progress, peaks, samples, first_model


def full(out, identity, torch, resume=False):
    cfg = identity['settings']
    check_device(cfg, torch)
    plan = restore(out/'plan.gz')
    start, report = plan['start'], plan['smoke']
    arm(remaining(start))
    if (report['status'] != 'ready' or report['identity'] != identity or
            report != json.loads((out/'smoke.json').read_text())):
        raise ValueError('Different environment, missing clearance or changed smoke report')
    ref = json.loads(REFERENCE.read_text())
    count = COMPARISONS * cfg['smoke_machines']
    if (report.get('smoke_digest') != ref['digest'] or ref['comparisons'] != count
            or report.get('parity_comparisons') != count
            or report.get('cuda_cpu_comparisons') != (count if torch is not None else 0)):
        raise ValueError('Missing or incomplete smoke parity check')
    key = fingerprint(plan)
    progress, peaks, samples, first_model = recover(out, cfg, key)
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
            if torch is not None:
                torch.cuda.synchronize()
            begin, cpu = time.perf_counter(), time.process_time()
            result, times = block(base, cfg['machines'], torch, False, guard)
            if torch is not None:
                torch.cuda.synchronize()
            sample = timing_sample(times, time.perf_counter()-begin, time.process_time()-cpu)
            guard()
            if result['base'] != base or result['comparisons'] != COMPARISONS * cfg['machines']:
                raise ValueError('Wrong block seed or size')
            if not isinstance(result.get('model'), dict) or not result['model']:
                raise ValueError('Missing trained model')
            if times.keys() != report['phase_seconds'].keys():
                raise ValueError('Block timing phases differ from smoke')
            peaks.include(_resources(torch))
            payload = dict(plan=key, index=i, data=result, timing=sample, resources=peaks)
            if len(json.dumps(payload, allow_nan=False).encode()) > CHECKPOINT_SIZE:
                raise ValueError('Local checkpoint size limit reached')
            checkpoint(out/f'block-{i:04d}.gz', payload)
            if i == 0:
                model_digest = export_model(out, result['model'])
            accumulate(progress, result)
            samples.append(sample)
            save('complete' if i+1 == cfg['blocks'] else 'partial')
            # Only a completed block and atomic summary reset the watchdog.
            arm(remaining(start))
            print('Completed block', i+1, 'of', cfg['blocks'], flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        save(failure_status(exc))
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
