"""One private 162 job. --check uses only fixed public development fixtures."""
import argparse
import itertools
import json
import os
from pathlib import Path
import re
import resource
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (1024, 2048, 4096, 8192, 24576)
SIZES = (128, 512)
VIEWS = 'ABCD'
ORDERS = list(itertools.permutations(range(4)))
STREAMS = ['wiring', 'roles', 'tables', 'records', 'perturbations',
           'shuffled_roles', 'fresh_scenes']
FLAGS = ['-std=c++17', '-O3', '-march=native', '-Wall', '-Wextra', '-Wpedantic']
LINK = {
    'learn': ['submit', 'learn', 'compile'],
    'ref': ['referee', 'generate', 'verify', 'decode'],
    'test': ['test', 'learn', 'compile', 'verify', 'generate', 'decode'],
}


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def save(path, obj):
    data = json.dumps(obj, sort_keys=True, indent=1) + '\n'
    require(len(data.encode()) < 900 * 1024, 'summary size')
    tmp = path.with_suffix('.tmp')
    tmp.write_text(data)
    tmp.replace(path)


def build(out):
    env = dict(os.environ, TMPDIR=str(out))
    for unit in sorted(set(itertools.chain(*LINK.values()))):
        src = ROOT / 'binary' / f'swap162_{unit}.cpp'
        subprocess.run(['g++', *FLAGS, '-c', str(src), '-o', unit + '.o'],
                       cwd=out, env=env, check=True)
    for name, units in LINK.items():
        subprocess.run(['g++', *[u + '.o' for u in units], '-o', name],
                       cwd=out, env=env, check=True)
    subprocess.run([out / 'test'], cwd=out, check=True)


def jobs(phase):
    # Nonoverlapping seed domains. Public fixture constants never enter a run.
    result = []
    for d in SIZES:
        for _ in range(32 if phase == 'scored' else 1):
            if phase == 'dev':
                seeds, order = [31, 37, 41, 43, 47, 53, 59], (3, 1, 0, 2)
            else:
                bit = 62 if phase == 'pilot' else 63
                seeds = [(1 << bit) | secrets.randbits(bit) for _ in STREAMS]
                order = ORDERS[secrets.randbelow(24)]
            result.append(dict(d=d, seeds=seeds, order=order))
    if phase != 'dev':
        values = [seed for world in result for seed in world['seeds']]
        require(len(values) == len(set(values)), 'duplicate stream key')
    return result


def invoke(out, program, arg, data):
    # All binaries receive anonymous pipes. The learner gets only length and
    # that exact prefix, in a new process with an empty working directory.
    p = subprocess.run([out / program, str(arg)], input=data, capture_output=True,
                       env={'LC_ALL': 'C'}, cwd=out / 'empty', close_fds=True)
    if p.returncode:
        message = p.stderr.decode(errors='replace').strip()
        if message.startswith(('unsafe ', 'evidence ')):
            raise RuntimeError('failed safety or evidence check: ' + message[:80])
        raise RuntimeError(program + ' integrity failure: ' + message[:80])
    return p.stdout


def evaluate(out, world, v):
    d, seeds = world['d'], world['seeds']
    params = (' '.join(map(str, [d, v, *seeds])) + '\n').encode('ascii')
    tape = invoke(out, 'ref', 'emit', params)
    stride = 4 + 2 * (d // 8 + 3 * d // 16)
    require(len(tape) == 8 + stride * LENGTHS[-1], 'recording size')
    packets = []
    for n in LENGTHS:
        packets.append(invoke(out, 'learn', n, tape[:8 + n * stride]))
    scores = json.loads(invoke(out, 'ref', 'score', params + tape + b''.join(packets)))
    require(set(scores) == set(map(str, LENGTHS)), 'missing checkpoint')
    for n, packet in zip(LENGTHS, packets):
        m = scores[str(n)]
        require(all(type(k) is str and type(x) is int and x >= 0 for k, x in m.items()),
                'non-count metric')
        require(m['unsafe'] == 0 and m['records'] == n, 'safety or length')
        m['packet_bytes'] = len(packet)
        m['tape_bytes'] = 8 + n * stride
        m['all_scopes'] = int(m['scopes'] == 3 * d // 16)
        m['all_cells'] = int(m['cells'] == 1024 * (3 * d // 16) - (v == 3))
        m['all_parts'] = int(m['parts'] == d // 4 and v != 2)
        m['unreported_pairs'] = 0 if v == 2 else 120 * (d // 4 - m['parts'])
        require(m['unreported_pairs'] >= 0, 'pair denominator')
        if n == LENGTHS[-1]:
            require(m['decoder_checked'] == m['complete'], 'decoder gate')
    return scores


def aggregate(stats, d, v, scores):
    target = stats.setdefault(str(d), {}).setdefault(VIEWS[v], {})
    for n, counts in scores.items():
        bucket = target.setdefault(n, {'worlds': 0})
        bucket['worlds'] += 1
        for k, value in counts.items():
            bucket[k] = bucket.get(k, 0) + value
        for metric in ('packet_bytes', 'proof_bytes', 'model_bytes'):
            if metric in counts:
                k = 'max_' + metric
                bucket[k] = max(bucket.get(k, 0), counts[metric])


def ms(start):
    return (time.monotonic_ns() - start) // 1_000_000


def footprint(out):
    disk = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    # Conservative bound for this sequential parent + one subprocess.
    rss = sum(resource.getrusage(who).ru_maxrss
              for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    require(rss < 2 * 1024**2 and disk < 200 * 1024**2, 'resource cap')
    return {'local_bytes': disk, 'peak_parent_plus_child_KiB_bound': rss}


def phase_run(out, phase, summary, begin):
    start = time.monotonic_ns()
    worlds = jobs(phase)
    if phase != 'dev':
        save(out / (phase + '-private.json'), dict(streams=STREAMS, worlds=worlds,
                                                   revision=summary['revision']))
    stage = summary[phase] = dict(totals={}, paired_complete={}, first_miss=None)
    for world in worlds:
        d = world['d']
        passed = set()
        for v in world['order']:
            stage['checking'] = {'d': d, 'view': VIEWS[v]}
            require(ms(begin) < 1_720_000, 'time cap')
            scores = evaluate(out, world, v)
            aggregate(stage['totals'], d, v, scores)
            full = scores['24576']
            if full['complete']:
                passed.add(VIEWS[v])
            elif not stage['first_miss']:
                stage['first_miss'] = dict(d=d, view=VIEWS[v], reason=(
                    'support' if not full['all_scopes'] else
                    'coverage' if not full['all_cells'] else 'parts or pair decisions'))
            stage.update(footprint(out))
            stage['elapsed_ms'] = ms(start)
            del stage['checking']
            save(out / 'progress.json', summary)
        pattern = ''.join(x if x in passed else '-' for x in VIEWS)
        counts = stage['paired_complete'].setdefault(str(d), {})
        counts[pattern] = counts.get(pattern, 0) + 1
    stage['elapsed_ms'] = ms(start)
    stage['worlds'] = len(worlds)
    if phase == 'scored':
        gates = {}
        for d in SIZES:
            gates[str(d)] = {}
            for v in VIEWS:
                full = stage['totals'][str(d)][v]['24576']
                require(full['worlds'] == 32, 'world count')
                gates[str(d)][v] = full['complete'] >= (31 if v in 'AB' else 32)
        stage['gates'] = gates
        stage['pass'] = all(all(v.values()) for v in gates.values())
    else:
        require(stage['first_miss'] is None, phase + ' incomplete')
    print(phase, len(worlds), 'worlds,', stage['elapsed_ms'], 'ms', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--revision')
    args = p.parse_args()
    begin = time.monotonic_ns()
    require(Path.cwd() == ROOT and sys.version_info[:2] == (3, 12), 'root or Python')
    if not args.check:
        require(re.fullmatch('[0-9a-f]{40}', args.revision), 'revision')
        require(subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
                == args.revision, 'pin mismatch')
        require(not subprocess.check_output(['git', 'status', '--porcelain',
                                             '--untracked-files=no']), 'tracked changes')
    out = args.out.resolve()
    require(out.parent == ROOT / 'runs', 'use a fresh runs subdirectory')
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'empty').mkdir()
    summary = dict(revision=args.revision or 'development', python=sys.version.split()[0],
                   compiler=subprocess.check_output(['g++', '-dumpfullversion']).decode().strip(),
                   flags=FLAGS, lengths=LENGTHS, streams=STREAMS)
    try:
        build(out)
        summary['setup_ms'] = ms(begin)
        phase_run(out, 'dev' if args.check else 'pilot', summary, begin)
        if not args.check:
            estimate = ms(begin) + 48 * summary['pilot']['elapsed_ms']
            summary['estimated_total_ms_with_margin'] = estimate
            save(out / 'progress.json', summary)
            require(estimate < 1_720_000, 'timing gate before scored keys')
            phase_run(out, 'scored', summary, begin)
        summary['elapsed_ms'] = ms(begin)
        summary.update(footprint(out))
        # Include the final summary itself in persistent disk accounting.
        save(out / 'summary.json', summary)
        summary.update(footprint(out))
        save(out / 'summary.json', summary)
    except Exception as err:
        summary['stopped'] = str(err)[:160]
        summary['elapsed_ms'] = ms(begin)
        save(out / 'failure-private.json', summary)
        raise


if __name__ == '__main__':
    main()
