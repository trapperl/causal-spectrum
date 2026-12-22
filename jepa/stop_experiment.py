"""Compare sequential sensing, forced counts, and fixed-time abstention."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from .model import JEPA
from .stop_events import run_events
from .stop_policy import STAGES, decide, observe
from .stop_world import LEVELS, N, arguments, prefixes, scene

TEST_PHASE = 84012
COUNTS = (3, 4, 8)


def cases():
    return ([('regular', k, s) for k in COUNTS for s in LEVELS]
            + [('continuous', None, s) for s in LEVELS]
            + [('uneven', k, s) for k in COUNTS for s in LEVELS[1:]])


def panel(teacher, seed, display, kind, count, sigma, threshold):
    rest, changes, labels, key = scene(seed, display, kind, count, TEST_PHASE)
    stream = prefixes(teacher, rest[:N], changes[:N], sigma, np.random.default_rng(key+[1]))
    choice, history = observe(stream, threshold)
    row = dict(seed=seed, display=display, kind=kind, truth=count, noise=sigma,
               views=choice.views, decision=choice.count, history=history)
    # The decision is frozen. Additional exposures only supply fixed-budget controls.
    for views, features in stream:
        history.append(decide(features, views, threshold).report)
    if choice.count is not None and labels is not None:
        row['events'] = run_events(choice.model, choice.features, labels[:N], teacher,
                                   rest[N:], changes[N:], labels[N:], sigma,
                                   np.random.default_rng(key+[3]))
    return row


def run(job):
    switches, folder, seed, display, threshold = job
    teacher = JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
    rows = []
    for kind, k, sigma in cases():
        rows.append(panel(teacher, seed, display, kind, k, sigma, threshold))
    path = folder/f'{seed}-{display}.json'
    path.write_text(json.dumps(rows, allow_nan=False, separators=(',', ':'))+'\n')
    print('Evaluated', seed, display, flush=True)
    return rows


def summarize(rows, budget=None, require_evidence=False):
    correct = wrong = abstain = views = 0
    stops = {str(t): 0 for t in STAGES}
    for row in rows:
        if budget is None:
            answer, spent = row['decision'], row['views']
        else:
            step = row['history'][STAGES.index(budget)]
            answer = step['proposed'] if step['accepted'] or not require_evidence else None
            spent = budget
        views += spent
        if answer is None:
            abstain += 1
        else:
            stops[str(spent)] += 1
            if answer == row['truth']:
                correct += 1
            else:
                wrong += 1
    return dict(n=len(rows), correct=correct, wrong=wrong, abstain=abstain,
                views=views, mean_views=views/len(rows), stops=stops)


def event_summary(rows):
    with_events = [r['events'] for r in rows if 'events' in r]
    if not with_events:
        return {}
    result = {}
    for name in ('adaptive', 'one', 'four', 'eight'):
        record = {k: sum(r[name][k] for r in with_events)
                  for k in ('correct', 'wrong', 'abstain', 'views', 'n')}
        record['mean_views'] = record['views']/record['n']
        if name == 'adaptive':
            record['stops'] = {str(t): sum(r[name]['stops'][str(t)] for r in with_events)
                               for t in STAGES}
        result[name] = record
    return result


def report(rows):
    result = {}
    for name in ('regular', 'uneven', 'continuous'):
        subset = [r for r in rows if r['kind'] == name]
        policies = {'adaptive': summarize(subset)}
        for t in STAGES:
            policies[f'forced_{t}'] = summarize(subset, t)
            policies[f'gated_{t}'] = summarize(subset, t, True)
        detail = []
        for kind, k, sigma in cases():
            if kind != name:
                continue
            selected = [r for r in subset if r['truth']==k and r['noise']==sigma]
            detail.append(dict(count=k, noise=sigma, adaptive=summarize(selected),
                               one=summarize(selected, 1), four=summarize(selected, 4),
                               eight=summarize(selected, 8), events=event_summary(selected)))
        result[name] = dict(policies=policies, events=event_summary(subset), by_condition=detail)
    return result


def main():
    args = arguments()
    path = args.out/'calibration.json'
    raw = path.read_bytes()
    calibration = json.loads(raw)
    threshold = calibration['fit']['threshold']
    folder = args.out/'panels'
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(args.switches, folder, seed, d, threshold) for seed in args.seeds for d in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for group in pool.map(run, jobs) for r in group]
    summary = report(rows)
    metadata = dict(seeds=args.seeds, threshold=threshold, calibration_sha256=sha256(raw).hexdigest(),
                    stages=STAGES, events_per_panel=N, numpy=np.__version__, summary=summary)
    (args.out/'stopping.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    for kind, entry in summary.items():
        print(kind, entry['policies']['adaptive'])


if __name__ == '__main__':
    main()
