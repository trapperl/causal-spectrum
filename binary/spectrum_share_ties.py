"""Post-score test of a stronger solo policy on the same six-arm XOR tasks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import spectrum_share_check as check


def trial(job):
    seed, arm = job
    with TemporaryDirectory() as folder:
        data, t = check.run(seed, arm, Path(folder), True, keep_ties=True)
    print(seed, arm, check.summary(data)['hits'], t['cpu_ns']/1e9, flush=True)
    return data, t


def compare(base, records):
    summary = json.loads((base/'summary.json').read_bytes())
    wins = {(w['seed'], w['target']) for w in summary['cases']}
    stats = {}
    for arm in ('a', 'b'):
        runs = [r for r, _ in records if r['arm'] == arm]
        costs = [t for _, t in records if t['arm'] == arm]
        scores = [check.summary(d) for d in runs]
        stats[arm] = {k: sum(s[k] for s in scores) for k in scores[0]}
        stats[arm]['cpu_ns'] = sum(t['cpu_ns'] for t in costs)
        stats[arm]['by_batch'] = [s['hits'] for s in scores]
        added = lost = 0
        for record in runs:
            seed = record['seed']
            original = json.loads((base/f'batch-{seed}.json').read_bytes())
            for j, r in enumerate(record['rows']):
                hit = r['distance'] == 0
                was_hit = original[arm]['rows'][j]['distance'] == 0
                added += hit and not was_hit
                lost += was_hit and not hit
                if hit:
                    wins.discard((seed, j+1))
        stats[arm].update(gains=added, losses=lost)
    stats['still_missed_by_both'] = list(map(list, sorted(wins)))
    return stats


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path, help='Scored directory containing the XOR summary')
    args = cli.parse_args()
    jobs = [(s, a) for i, s in enumerate(check.JOINT) for a in ('ab' if i % 2 == 0 else 'ba')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        trials = list(pool.map(trial, jobs))
    stats = compare(args.directory, trials)
    check.write(args.directory/'ties.json', dict(trials=trials, stats=stats))
    print(stats)
