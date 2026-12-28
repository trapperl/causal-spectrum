"""Driver for the private, once-only study 157. See GROUPS157.md."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import secrets
import subprocess
from time import monotonic_ns, process_time_ns

import groups157_chess as chess
import groups157_eval as meter
import groups157_meter as learner

CASES = meter.CASES + ('chess',)
SIZES = (64, 1024)


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, sort_keys=True, separators=(',', ':')) + '\n')
    tmp.replace(path)


def counts(target, obj):
    """Only integer totals and counts go in the publishable summary."""
    for k, v in obj.items():
        if k in ('model', 'trace', 'hash', 'first_mismatch', 'signed_eighths',
                 'comparisons', 'revision', 'seed', 'key', 'passed', 'truth'):
            continue
        if type(v) in (int, bool):
            target[k] = target.get(k, 0) + int(v)
        elif isinstance(v, dict):
            counts(target.setdefault(k, {}), v)


def record(summary, d, name, i, trial):
    cell = summary['cells'].setdefault(f'{d}/{name}', dict(
        n=0, successes=0, failed_indices=[], totals={}, paired_WLT={}))
    cell['n'] += 1
    cell['successes'] += int(trial['passed'])
    if not trial['passed']:
        cell['failed_indices'].append(i)
    counts(cell['totals'], trial)
    for control, (ours, other) in trial['comparisons'].items():
        col = cell['paired_WLT'].setdefault(control, [0, 0, 0])
        col[0 if ours > other else 1 if ours < other else 2] += 1
    if name == 'distractors':
        record(summary, d, 'A2', i, trial['revision'])


def test_summary():
    tiny = {'cells': {}}
    for i in range(3):
        record(tiny, 64, 'demo', i, {'passed': i != 1, 'queries': 7,
            'model': [10, 2], 'comparisons': {'other': (i, 1)}})
    result = tiny['cells']['64/demo']
    if (result['paired_WLT'] != {'other': [1, 1, 1]} or result['successes'] != 2 or
            result['failed_indices'] != [1] or result['totals'] != {'queries': 21}):
        raise AssertionError('aggregation')


def stages(summary, out, mode, deadline):
    test_summary()
    learner.checks()
    meter.checks()
    referee = chess.prepare()
    chess.checks(referee)
    summary['checks'] = 'passed'
    if mode == 'checks':
        summary['status'] = 'checked'
        return
    n = 32 if mode == 'full' else 1
    keys = {}
    for d in SIZES:
        for j, name in enumerate(CASES):
            keys[f'{d}/{name}'] = ([secrets.randbits(256) for _ in range(n)]
                                   if mode == 'full' else [1570000 + 100*d + j])
    flat = [k for group in keys.values() for k in group]
    if len(set(flat)) != len(flat):
        raise ValueError('duplicate keys')
    write(out/'private-keys.json', keys)
    summary['keys_sha256'] = sha256((out/'private-keys.json').read_bytes()).hexdigest()
    for d in SIZES:
        for name in CASES:
            for i, seed in enumerate(keys[f'{d}/{name}']):
                if monotonic_ns() >= deadline:
                    summary['status'] = 'partial-time'
                    return
                summary['current'] = [d, name, i]
                start = process_time_ns()
                detail = (chess.trial(d, seed, referee, trace=(i == 0)) if name == 'chess'
                          else meter.trial(d, name, seed, trace=(i == 0)))
                detail['cpu_ns'] = process_time_ns() - start
                write(out/f'private-{d}-{name}-{i:02}.json', detail)
                record(summary, d, name, i, detail)
                summary['completed_keys'] += 1
                if i == n-1 or i % 8 == 7:
                    write(out/'summary.json', summary)
    summary.pop('current', None)
    if len(summary['cells']) != len(SIZES) * (len(CASES) + 1):
        raise AssertionError('missing cell')
    if mode == 'smoke':
        summary['status'] = 'smoke-complete'
        return
    for label, cell in summary['cells'].items():
        if cell['n'] != 32:
            raise AssertionError('incomplete keys')
        cell['required'] = 32 if label.endswith('/null') else 31
        cell['passed'] = cell['successes'] >= cell['required']
    summary['status'] = 'complete'
    summary['passed'] = all(v['passed'] for v in summary['cells'].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('checks', 'smoke', 'full'))
    ap.add_argument('--revision', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.mode == 'full' or args.revision != 'development':
        rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        if rev != args.revision or subprocess.check_output(
                ['git', 'status', '--porcelain', '--untracked-files=no']):
            raise SystemExit('need a clean checkout of the pinned revision')
    if not args.out.resolve().is_relative_to(Path('runs').resolve()):
        raise SystemExit('use a new directory under runs/')
    os.umask(0o077)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic_ns()
    cpu = process_time_ns()
    deadline = start + (1500 if args.mode == 'full' else 90) * 10**9
    summary = dict(study=157, mode=args.mode, revision=args.revision,
                   python=platform.python_version(), sizes=list(SIZES), gpu=False,
                   compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                   status='running', completed_keys=0, cells={})
    try:
        stages(summary, out, args.mode, deadline)
    except Exception as exc:
        summary.update(status='invalid', exception=type(exc).__name__)
        raise
    finally:
        summary.update(elapsed_ns=monotonic_ns()-start, cpu_ns=process_time_ns()-cpu,
                       peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(out/'summary.json', summary)
    print(args.mode, summary['status'], summary['completed_keys'], 'completed keys')
    if summary['status'] == 'partial-time':
        raise SystemExit(2)
    if args.mode == 'smoke':
        print('Development only. No scientific verdict.')
        if any(cell['successes'] != 1 for cell in summary['cells'].values()):
            raise SystemExit('unexpected development fixture failure')
        if summary['elapsed_ns'] * 32 > 1500 * 10**9:
            raise SystemExit('conservative estimate exceeds full stage time budget')


if __name__ == '__main__':
    main()
