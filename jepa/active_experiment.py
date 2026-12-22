"""Fit policies on unlabeled traces and score fixed and adaptive paths on fresh episodes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .active_policy import Controller, PRICE, THRESHOLD, fit, fixed, play
from .active_world import read

FAMILIES = ('direct', 'hidden', 'continuous')
SCHEDULES = [(a, b) for a in (1, 2, 4, 8) for b in (0, 1, 2, 4) if a+b+int(b>0)<=8]
VARIANTS = {'learned': (PRICE, True), 'static': (PRICE, False),
            'cheap': (.01, True), 'expensive': (.12, True)}


def streams(row, family):
    names = ('a_discrete' if family=='direct' else 'a_smooth',
             'b_discrete' if family=='hidden' else 'b_smooth')
    return tuple({h['views']: h for h in row[name]} for name in names)


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def select_schedule(pairs):
    grid = []
    for a, b in SCHEDULES:
        outcomes = [play(x, y, fixed(a, b)) for x, y in pairs]
        n = len(outcomes)
        passes = sum(r['decision'] is not None for r in outcomes)
        cost = sum(r['cost'] for r in outcomes)
        grid.append(dict(a=a, b=b, passes=passes, cost=cost, n=n,
                         value=(passes-PRICE*cost)/n))
    return sorted(grid, key=lambda r: (-r['value'],r['cost'],r['a'],r['b']))


def filename(name):
    return 'controller.json' if name == 'learned' else f'controller-{name}.json'


def train(folder):
    import sklearn
    rows = read(folder, 'fit')
    assert all(r['split']=='fit' for r in rows)
    pairs = [streams(r, family) for r in rows for family in FAMILIES]
    calibration = dict(sklearn=sklearn.__version__, digest=digest(rows),
                       schedules=select_schedule(pairs), variants=VARIANTS)
    for name, (price, dynamic) in VARIANTS.items():
        model = fit(pairs, price, dynamic)
        model.save(folder/filename(name))
        print('Fitted', name, price, flush=True)
    (folder/'fit-report.json').write_text(json.dumps(calibration, indent=2)+'\n')


def policies(folder):
    schedule = json.loads((folder/'fit-report.json').read_text())['schedules'][0]
    group = {name: Controller.load(folder/filename(name)) for name in VARIANTS}
    group.update(a_only=fixed(8,0), switch_1=fixed(1,4), switch_2=fixed(2,4),
                 switch_4=fixed(4,2), calibrated_fixed=fixed(schedule['a'],schedule['b']))
    return group


def outcome(result, family, k):
    if result['decision'] is None:
        return 'unresolved'
    appropriate = family == ('hidden' if result['b'] else 'direct')
    return 'correct' if appropriate and result['decision']==k else 'wrong'


def score(row, family, policy):
    a, b = streams(row, family)
    result = play(a, b, policy)
    answer = outcome(result, family, row['k'])
    # Any single realized sequence can be copied by a fixed prefix schedule.
    # For unresolved trials, check if a solution was still reachable on pausing.
    possible, remaining = False, False
    if family != 'continuous' and answer == 'unresolved':
        for ca, cb in SCHEDULES:
            path = play(a, b, fixed(ca, cb))
            if outcome(path, family, row['k'])=='correct':
                possible = True
                # Before B we can stay or switch. Once on B there is no going back.
                if (not result['b'] and path['a'] >= result['a']) or (
                        result['b'] and path['a']==result['a'] and path['b']>result['b']):
                    remaining = True
    return dict(seed=row['seed'], display=row['display'], family=family,
                truth=row['k'] if family!='continuous' else None,
                sigma_a=row['sigma_a'], sigma_b=row['sigma_b'], outcome=answer, **result,
                missed=possible, premature=remaining)


def summarize(records):
    n = len(records)
    counts = Counter(r['outcome'] for r in records)
    cost = sum(r['cost'] for r in records)
    views = sum(r['a']+r['b'] for r in records)
    correct, wrong = counts['correct'], counts['wrong']
    return dict(n=n, correct=correct, wrong=wrong, unresolved=counts['unresolved'],
                early_pauses=sum(r['early'] for r in records),
                missed=sum(r['missed'] for r in records),
                premature=sum(r['premature'] for r in records),
                switches=sum(bool(r['b']) for r in records),
                repeats=sum(r['a']>1 or r['b']>1 for r in records),
                mean_views=views/n, mean_cost=cost/n, total_cost=cost,
                net=(correct-wrong-PRICE*cost)/n,
                paths=dict(sorted(Counter(f"A{r['a']}B{r['b']}" for r in records).items())))


def evaluate(rows, policy):
    records = []
    for row in rows:
        trio = [score(row, family, policy) for family in FAMILIES]
        def initial(rec):
            return [step for step in rec['trace'] if step[0]=='a']
        assert initial(trio[1]) == initial(trio[2])
        records.extend(trio)
    summary = {'all': summarize(records)}
    for family in FAMILIES:
        subset = [r for r in records if r['family']==family]
        summary[family] = summarize(subset)
        if family != 'continuous':
            summary[family]['counts'] = {
                str(k): summarize([r for r in subset if r['truth']==k])
                for k in sorted({r['truth'] for r in subset})}
    return records, summary


def run(folder):
    rows = read(folder, 'test')
    assert all(r['split']=='test' for r in rows)
    report = dict(threshold=THRESHOLD, price=PRICE, test_digest=digest(rows),
                  fit=json.loads((folder/'fit-report.json').read_text()), policies={})
    (folder/'decisions').mkdir(exist_ok=True)
    for name, policy in policies(folder).items():
        records, report['policies'][name] = evaluate(rows, policy)
        (folder/'decisions'/f'{name}.json').write_text(
            json.dumps(records, separators=(',', ':'), allow_nan=False)+'\n')
        d = report['policies'][name]['all']
        print(name, d['correct'], d['wrong'], d['unresolved'], round(d['mean_cost'],3),
              'missed', d['missed'], 'premature', d['premature'], flush=True)
    (folder/'active.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/active'))
    parser.add_argument('--phase', choices=('train','evaluate','both'), default='both')
    args = parser.parse_args()
    if args.phase != 'evaluate':
        train(args.out)
    if args.phase != 'train':
        run(args.out)


if __name__ == '__main__':
    main()
