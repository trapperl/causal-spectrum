"""Revisit paused test cases when a clearer (sigma 0.10) session becomes available."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .active_policy import Controller, THRESHOLD, play
from .active_world import COUNTS, LEVELS, clean, read, scan
from .model import JEPA
from .train import SEEDS

SIGMA = .10
FRESH = 75206
SENSORS = {'direct': ('a_discrete', 'b_smooth'),
           'hidden': ('a_smooth', 'b_discrete'),
           'continuous': ('a_smooth', 'b_smooth')}


def deferred(rows, controller):
    """Record only scenes with no primary commitment, including budget exhaustion."""
    pauses = defaultdict(dict)
    for r in rows:
        if r['split'] != 'test':
            raise ValueError('The follow-up uses the test split only')
        key = (r['seed'], r['display'], r['k'], LEVELS.index(r['sigma_a']))
        for family, names in SENSORS.items():
            a, b = ({item['views']: item for item in r[name]} for name in names)
            prior = play(a, b, controller)
            if prior['decision'] is None:
                pauses[key][family] = prior
    return pauses


def acquire(get):
    """Obtain one A view and only if it fails pay for switching and one B view."""
    first = get(0)
    if first['strength'] >= THRESHOLD:
        return dict(a=first, b=None, decision=first['proposed'], extra_cost=1)
    second = get(1)
    decision = second['proposed'] if second['strength'] >= THRESHOLD else None
    return dict(a=first, b=second, decision=decision, extra_cost=3)


def generate(job):
    root, seed, display, requests = job
    teacher = JEPA.load(root/f'{seed}-baseline'/'step-320.npz')
    result = []
    for case, families in requests:
        _, _, k, level = case
        key, rest, _, _, signals = clean(seed, display, 'test', k, level)
        cache = {}

        def measure(name):
            if name not in cache:
                # Preserve the original matching across triplets. The extra
                # stream identifier makes the new noise independent of training.
                channel = int(name.startswith('b_'))
                row = scan(teacher, rest, signals[name], SIGMA, key+[FRESH, channel], 1)[0]
                cache[name] = dict(strength=row['strength'], proposed=row['proposed'])
            return cache[name]

        if families is None:  # Optional precomputation of all counterfactuals.
            for name in signals:
                measure(name)
        else:
            for family in families:
                acquire(lambda i: measure(SENSORS[family][i]))
        result.append(dict(case=case, readings=cache))
    return result


def readings(root, workers, pauses=None):
    jobs = defaultdict(list)
    for seed in SEEDS:
        for d in range(4):
            for k in COUNTS['test']:
                for level in range(len(LEVELS)):
                    case = (seed, d, k, level)
                    if pauses is None or case in pauses:
                        families = None if pauses is None else list(pauses[case])
                        jobs[seed, d].append((case, families))
    with ProcessPoolExecutor(workers) as pool:
        batches = pool.map(generate, [(root, seed, d, req) for (seed, d), req in jobs.items()])
        return [panel for batch in batches for panel in batch]


def summarize(rows):
    cost = sum(r['extra_cost'] for r in rows)
    totals = {key: sum(r['outcome'] == key for r in rows)
              for key in ('recovered', 'failed', 'false', 'withheld')}
    assert sum(totals.values()) == len(rows)
    return dict(n=len(rows), **totals, extra_cost=cost, mean_extra_cost=cost/len(rows) if rows else None,
                switches=sum(r['b'] is not None for r in rows))


def evaluate(pauses, panels):
    lookup = {tuple(p['case']): p['readings'] for p in panels}
    records = []
    for case, families in pauses.items():
        seed, display, k, level = case
        for family, prior in families.items():
            sensors = SENSORS[family]
            # The follow-up rule sees only the requested measurement, in A/B order.
            result = acquire(lambda i: lookup[case][sensors[i]])
            chosen = sensors[int(result['b'] is not None)]
            if result['decision'] is None:
                outcome = 'withheld' if family == 'continuous' else 'failed'
            elif chosen.endswith('_discrete') and result['decision'] == k:
                outcome = 'recovered'
            else:
                outcome = 'false'
            records.append(dict(seed=seed, display=display, k=k, sigma_a=LEVELS[level],
                                family=family, prior_cost=prior['cost'], prior_early=prior['early'],
                                outcome=outcome, **result))
    summary = {family: summarize([r for r in records if r['family'] == family]) for family in SENSORS}
    summary['all'] = summarize(records)
    return dict(sigma=SIGMA, threshold=THRESHOLD, fresh_stream=FRESH, summary=summary, records=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/active'))
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--workers', type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--precompute-only', action='store_true')
    mode.add_argument('--from-cache', action='store_true')
    args = parser.parse_args()
    cache = args.out/'revisit-cache.json'
    if args.precompute_only:
        args.out.mkdir(exist_ok=True, parents=True)
        panels = readings(args.switches, args.workers)
        cached = dict(sigma=SIGMA, fresh_stream=FRESH, panels=panels)
        cache.write_text(json.dumps(cached, allow_nan=False)+'\n')
        print('Precomputed', len(panels), 'triplets')
        return
    controller = Controller.load(args.out/'controller.json')
    pauses = deferred(read(args.out, 'test'), controller)
    if args.from_cache:
        cached = json.loads(cache.read_text())
        if cached['sigma'] != SIGMA or cached['fresh_stream'] != FRESH:
            raise ValueError('Follow-up cache differs from the requested experiment')
        panels = cached['panels']
    else:
        panels = readings(args.switches, args.workers, pauses)
    result = evaluate(pauses, panels)
    (args.out/'revisit.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
