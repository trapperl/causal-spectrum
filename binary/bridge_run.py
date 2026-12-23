"""Time the Walsh and JEPA study and checkpoint each independent block."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import signal
import time

from night_run import (CAP, LIMIT, PUBLIC, RESERVE, WATCHDOG, CounterMax, _env,
                       _resources, arm, estimate)
from night_store import RUNS, checkpoint, lock, restore, write
from world_run import (CHECKPOINT_SIZE, check_device, export_model, failure_status, live,
                       publish, timing_sample, timing_summary as _timing_summary)
from bridge_experiment import COMPARISONS, accumulate, blank, block, fingerprint, summarize
from bridge_verify import denominators


BLOCKS = 16
MACHINES = 64
ATTACHMENT_LIMIT = 16 * 1024**2
REFERENCE = Path(__file__).with_name('bridge-results') / 'cpu.json'


def settings(profile):
    if profile not in ('pilot', 'overnight'):
        raise ValueError('Unknown run profile')
    pilot = profile == 'pilot'
    return dict(study='011', profile=profile, device='cpu' if pilot else 'cuda',
                jepa_device='cpu', steps=4 if pilot else 320, smoke_steps=4,
                blocks=2 if pilot else BLOCKS, machines=4 if pilot else MACHINES,
                base=1299500 if pilot else 1_300_000, stride=100, smoke_base=1299800,
                smoke_machines=4, timing_base=1299400 if pilot else 1299900,
                limit_seconds=LIMIT, checkpoint_timeout_seconds=WATCHDOG,
                cuda_allocator_bytes=CAP)


def environment(cfg, expected):
    # Reuse the 003 checkout, version and CUDA checks. Pin all study modules
    # and the CPU reference in the local plan across process restarts.
    identity, torch = _env(cfg, expected)
    root = Path(__file__).resolve().parent
    sources = (sorted(root.glob('bridge_*.py')) + sorted(root.glob('world_*.py'))
               + sorted((root.parent/'jepa').glob('*.py')))
    identity['bridge_code'] = fingerprint({
        p.relative_to(root.parent).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in sources})
    identity['bridge_reference'] = sha256(REFERENCE.read_bytes()).hexdigest()
    return identity, torch


def attachment(path):
    """Bound and fingerprint the local archive without deserializing weights."""
    if (path.is_symlink() or not path.is_file()
            or not 0 < path.stat().st_size <= ATTACHMENT_LIMIT):
        raise ValueError('Missing, empty or invalid JEPA attachment')
    return sha256(path.read_bytes()).hexdigest()


def timing_summary(samples, machines, elapsed, steps):
    times = _timing_summary(samples, machines, elapsed)
    # For each degree the timed Walsh operation includes four folds and
    # a refit. Different sparsity levels reuse the same correlations.
    times['model_fits'] *= 5
    updates = steps * len(samples)
    training = times['phase_seconds'].get('jepa', 0)
    times.update(jepa_models=len(samples), jepa_steps=updates,
                 jepa_seconds_per_step=round(training/updates, 9) if updates else None)
    return times


def matches(record, base, machines, steps):
    return (record.get('base') == base and record.get('per_condition') == machines
            and record.get('steps') == steps
            and record.get('comparisons') == COMPARISONS * machines)


def clock():
    return dict(wall=time.time(), boot=time.clock_gettime(time.CLOCK_BOOTTIME))


def remaining(start):
    # Keep both the original wall deadline and a clock that counts suspension.
    now = clock()
    if now['wall'] < start['wall']:
        raise RuntimeError('Clock predates the smoke stage')
    return LIMIT - max(now[k] - start[k] for k in ('wall', 'boot'))


def check(start, torch):
    if remaining(start) <= RESERVE:
        raise TimeoutError('Deadline near. Keeping completed blocks.')
    _resources(torch)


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
    pilot, _ = block(cfg['smoke_base'], cfg['smoke_machines'], cfg['smoke_steps'],
                     torch, True, guard)
    count = pilot['comparisons']
    if (not matches(pilot, cfg['smoke_base'], cfg['smoke_machines'], cfg['smoke_steps'])
            or count <= 0 or count != ref['comparisons']
            or fingerprint(pilot['core']) != ref['digest']):
        raise AssertionError('Experiment 011 smoke differs from its CPU reference')
    denominators(pilot)
    if torch is not None:
        torch.cuda.synchronize()
    guard()
    parity = dict(cuda_cpu_comparisons=count if torch is not None else 0,
                  parity_comparisons=count, smoke_digest=ref['digest'])
    live(out, cfg, start, 'smoke', 'timing', parity)
    cpu_begin = time.process_time()
    begin = time.perf_counter()
    timing, times = block(cfg['timing_base'], cfg['machines'], cfg['steps'], torch, False, guard)
    if torch is not None:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    sample = timing_sample(times, seconds, time.process_time()-cpu_begin)
    if not matches(timing, cfg['timing_base'], cfg['machines'], cfg['steps']):
        raise ValueError('Wrong timing block seed, size or training steps')
    denominators(timing)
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
        if (saved['plan'] != key or saved['index'] != i
                or not matches(saved['data'], base, cfg['machines'], cfg['steps'])):
            raise ValueError('Checkpoint does not match this plan')
        if i == 0:
            if attachment(out/'attachment.npz') != saved['attachment_digest']:
                raise ValueError('JEPA attachment differs from the first checkpoint')
            first_model = saved['data']['model']
        samples.append(saved['timing'])
        sizes.append(denominators(saved['data']))
        accumulate(progress, saved['data'])
        peaks.include(saved['resources'])
    return progress, peaks, samples, sizes, first_model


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
    progress, peaks, samples, sizes, first_model = recover(out, cfg, key)
    peaks.include(report['resources'])
    done = progress['completed']
    if not resume and (done or (out/'summary.json').exists()):
        raise ValueError('Existing run requires explicit --resume')
    if not done and (out/'model.json').exists():
        raise ValueError('Model exists without a first checkpoint')
    archive = out/'attachment.npz'
    if not done and (archive.is_symlink() or (archive.exists() and not resume)):
        raise ValueError('Unexpected JEPA attachment before first block')
    model_digest = export_model(out, first_model) if done else None

    def save(status):
        elapsed = round(LIMIT-remaining(start), 6)
        summary = dict(status=status, identity=identity, plan=key, smoke=report['smoke_digest'],
                       estimate_seconds=report['estimated_full_seconds'],
                       elapsed_seconds=elapsed, model_digest=model_digest,
                       timing=timing_summary(samples, cfg['machines'], elapsed, cfg['steps']),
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
            if torch is not None:
                torch.cuda.synchronize()
            begin, cpu = time.perf_counter(), time.process_time()
            options = dict(export=archive) if i == 0 else {}
            result, times = block(base, cfg['machines'], cfg['steps'], torch, False, guard,
                                  **options)
            if torch is not None:
                torch.cuda.synchronize()
            sample = timing_sample(times, time.perf_counter()-begin, time.process_time()-cpu)
            guard()
            if not matches(result, base, cfg['machines'], cfg['steps']):
                raise ValueError('Wrong block seed, size or training steps')
            if not isinstance(result.get('model'), dict) or not result['model']:
                raise ValueError('Missing trained model')
            if times.keys() != report['phase_seconds'].keys():
                raise ValueError('Block timing phases differ from smoke')
            peaks.include(_resources(torch))
            counts = denominators(result)
            payload = dict(plan=key, index=i, data=result, timing=sample, resources=peaks)
            if i == 0:
                payload['attachment_digest'] = attachment(archive)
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
