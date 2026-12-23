"""Time-bounded, resumable RTX 4090 study with a complete CPU rehearsal."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import resource
import shutil
import signal
import time

import numpy as np

from night_experiment import (EPISODES, FIRST, STRIDE, FULL, SMALL, PHASES, OFFSETS,
                              accumulate, blank, block, fingerprint, summarize)
from night_store import RUNS, checkpoint, lock, restore, write
from reuse_scale import BANK, revision

LIMIT = 8 * 3600
WATCHDOG = 25 * 60
RESERVE = 120
BLOCKS = 320
CAP = 2**31
PUBLIC = 1 << 20
REFERENCE = Path(__file__).with_name('night-results') / 'cpu.json'


def settings(profile):
    if profile not in ('pilot', 'overnight'):
        raise ValueError('Invalid profile')
    pilot = profile == 'pilot'
    return dict(profile=profile, device='cpu' if pilot else 'cuda', size='tiny' if pilot else 'full',
                episodes_per_seed=960 if pilot else EPISODES, blocks=2 if pilot else BLOCKS,
                layout=list(FULL), phases=list(PHASES), offsets=list(OFFSETS),
                base=299500 if pilot else FIRST, stride=STRIDE, smoke_base=299800,
                timing_base=299400 if pilot else 299900,
                limit_seconds=LIMIT, checkpoint_timeout_seconds=WATCHDOG,
                validation='4 new per 12', future_feedback_bits=32, clean_audit_bits=64,
                candidate_count=298 if pilot else 96190, local_endings=39,
                noise_percent=[0, 10, 20], stress_percent=[5, 15, 30])


def budget(start, mono):
    # Keep the original wall deadline across restarts and also bound this
    # process on a non-adjustable clock, including sleep on Linux.
    elapsed = max(time.time() - start, time.clock_gettime(time.CLOCK_BOOTTIME) - mono)
    return LIMIT - elapsed


def arm(remaining):
    # SIG_DFL makes the kernel enforce the deadline even inside a native
    # compute call. Only a completed checkpoint restarts this progress timer.
    if remaining <= 0:
        raise TimeoutError('Hard deadline reached')
    signal.setitimer(signal.ITIMER_REAL, min(WATCHDOG, remaining))


def bounded_write(path, obj):
    b = json.dumps(obj, indent=2, allow_nan=False).encode()
    if len(b)+1 >= PUBLIC:
        raise ValueError('Public summary size limit reached')
    write(path, obj)


def _env(cfg, expected):
    root = Path(__file__).resolve().parent
    sources = sorted(root.glob('night_*.py')) + [root/name for name in
               ('reuse_scale.py', 'reuse_bank.py', 'discovery_policy.py')]
    versions = dict(python=platform.python_version(), numpy=np.__version__)
    commit = revision()
    torch = None
    if cfg['device'] == 'cuda':
        if not expected or expected != commit:
            raise ValueError('CUDA requires the full reviewed code commit at HEAD')
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        mem = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., CAP/mem), 0)
        torch.cuda.reset_peak_memory_stats()
        versions.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                        device=torch.cuda.get_device_name(0))
    identity = dict(settings=cfg, versions=versions, commit=commit,
                    bank=sha256(BANK.read_bytes()).hexdigest(),
                    reference=sha256(REFERENCE.read_bytes()).hexdigest(),
                    code=fingerprint({p.name: sha256(p.read_bytes()).hexdigest() for p in sources}))
    return identity, torch


def _resources(torch):
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    gpu = int(torch.cuda.max_memory_reserved()) if torch is not None else 0
    if peak >= 14*2**30 or gpu > CAP:
        raise MemoryError('Memory safety margin exceeded')
    return dict(host_peak_bytes=peak, cuda_reserved_peak_bytes=gpu)


def estimate(seconds, count):
    """One real full-size timing block, 20 percent margin plus I/O allowance."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Invalid timing sample')
    return math.ceil((1.20*seconds + 0.5)*count)


def smoke(out, identity, torch, start, mono):
    cfg = identity['settings']
    def check():
        if budget(start, mono) <= RESERVE:
            raise TimeoutError('Insufficient time to complete smoke')
        _resources(torch)
    ref = json.loads(REFERENCE.read_text())
    # Same full 96,190-candidate reference even for the quick CPU rehearsal.
    record, _ = block(cfg['smoke_base'], 120, SMALL, 'full', torch, True, check)
    if fingerprint(record) != ref['digest'] or record['signatures'] != ref['search']:
        raise AssertionError('Smoke decisions differ from the committed CPU replay')
    timing_start = time.perf_counter()
    pilot, times = block(cfg['timing_base'], cfg['episodes_per_seed'], FULL, cfg['size'],
                         torch, False, check)
    elapsed = time.perf_counter() - timing_start
    stats = blank()
    accumulate(stats, pilot)
    duration = estimate(elapsed, cfg['blocks'])
    fits = duration + RESERVE < budget(start, mono)
    report = dict(identity=identity, status='ready' if fits else 'too_long',
                  smoke_digest=ref['digest'], parity_prefixes=4*120*8,
                  cuda_cpu_prefixes=4*120*8 if torch is not None else 0,
                  timing_digest=fingerprint(pilot), timing_seconds=round(elapsed, 4),
                  phase_seconds={k: round(v, 4) for k, v in times.items()},
                  episodes_per_second=round(sum(FULL)*cfg['episodes_per_seed']/elapsed, 2),
                  estimated_full_seconds=duration, timing_rates=summarize(stats)['rates']['standard'],
                  resources=_resources(torch))
    bounded_write(out/'smoke.json', report)
    checkpoint(out/'plan.gz', dict(start=start, smoke=report))
    print('Smoke', report['status'], 'estimated full seconds', duration, flush=True)
    if not fits:
        raise TimeoutError('Workload exceeds the overnight limit. Do not start.')
    return report


def _load_blocks(out, plan_key, cfg):
    progress = blank()
    peaks = CounterMax()
    for j, p in enumerate(sorted(out.glob('block-*.gz'))):
        if p.name != f'block-{j:04d}.gz' or j >= cfg['blocks']:
            raise ValueError('Unexpected checkpoint sequence')
        record = restore(p)
        if (record['plan'] != plan_key or record['index'] != j or
                record['data']['base'] != cfg['base'] + cfg['stride']*j):
            raise ValueError('Checkpoint does not belong to this plan')
        accumulate(progress, record['data'])
        peaks.include(record['resources'])
    return progress, peaks


class CounterMax(dict):
    def include(self, values):
        for k, v in values.items():
            self[k] = max(v, self.get(k, 0))


def full(out, identity, torch, mono, resume=False):
    cfg = identity['settings']
    plan = restore(out/'plan.gz')
    start, report = plan['start'], plan['smoke']
    if (report['identity'] != identity or report['status'] != 'ready'
            or report != json.loads((out/'smoke.json').read_text())):
        raise ValueError('Changed settings, code, smoke or incompatible environment')
    if time.time() < start:
        raise RuntimeError('Clock predates initial run')
    def remaining():
        return budget(start, mono)
    arm(remaining())
    key = fingerprint(plan)
    progress, peaks = _load_blocks(out, key, cfg)
    peaks.include(report['resources'])
    prev = progress['completed']
    if prev == cfg['blocks'] and not resume:
        raise ValueError('Completed run already exists')
    if not resume and (prev or (out/'summary.json').exists()):
        raise ValueError('Interrupted run requires --resume')
    count = cfg['blocks'] - prev
    projected = report['estimated_full_seconds'] * count / cfg['blocks']

    def publish(status):
        peaks.include(_resources(torch))
        summary = dict(status=status, identity=identity, plan=key, smoke=report['smoke_digest'],
                       estimate_seconds=report['estimated_full_seconds'],
                       elapsed_seconds=round(LIMIT-remaining(), 2), resources=peaks,
                       **summarize(progress))
        bounded_write(out/'summary.json', summary)
    if count == 0:
        publish('complete')
        return
    if remaining() <= projected + RESERVE:
        publish('insufficient_time')
        raise TimeoutError('Estimated remaining work would exceed the time limit')
    publish('partial')
    def check_time():
        if remaining() <= RESERVE:
            raise TimeoutError('Early cutoff, partial results retained')
        _resources(torch)
    try:
        for j in range(prev, cfg['blocks']):
            check_time()
            if shutil.disk_usage(out).free < 2**30:
                raise OSError('Less than one GiB free')
            data, times = block(cfg['base'] + cfg['stride']*j, cfg['episodes_per_seed'],
                                FULL, cfg['size'], torch, False, check_time)
            check_time()
            cp = dict(index=j, plan=key, data=data, phase_seconds=times,
                      resources=_resources(torch))
            # At the fixed count, even the uncompressed ceiling is under 1.3 GiB.
            if len(json.dumps(cp, allow_nan=False).encode()) > 4*2**20:
                raise ValueError('Checkpoint too large')
            checkpoint(out/f'block-{j:04d}.gz', cp)
            accumulate(progress, data)
            publish('complete' if j+1 == cfg['blocks'] else 'partial')
            arm(remaining())
            print('Completed block', j+1, 'of', cfg['blocks'], flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        # The last good summary is already on disk even for a hard kill.
        publish('stopped' if isinstance(exc, (KeyboardInterrupt, TimeoutError)) else 'failed')
        raise


def main():
    start = time.time()
    mono = time.clock_gettime(time.CLOCK_BOOTTIME)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=('pilot', 'overnight'), required=True)
    p.add_argument('--stage', choices=('smoke', 'full'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--commit')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    cfg = settings(args.profile)
    out = args.out.resolve()
    if not out.is_relative_to(RUNS.resolve()) or out == RUNS.resolve():
        p.error('Use a dedicated folder under runs/')
    if args.resume and args.stage != 'full':
        p.error('Resume is only for an interrupted full run')
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    arm(LIMIT)
    try:
        with lock(out, RUNS/'.night-gpu.lock' if cfg['device'] == 'cuda' else None):
            if args.stage == 'smoke':
                if any(out.iterdir()):
                    raise FileExistsError('Use a fresh output directory for smoke')
            else:
                plan = restore(out/'plan.gz')
                arm(budget(plan['start'], mono))
            identity, torch = _env(cfg, args.commit)
            if args.stage == 'smoke':
                smoke(out, identity, torch, start, mono)
            else:
                full(out, identity, torch, mono, args.resume)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
