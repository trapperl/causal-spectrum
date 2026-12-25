"""Replay a scored two-rule goal alongside all controls, including stronger solos."""
import argparse
import json
from pathlib import Path

import spectrum_share_review as review
import spectrum_share_view as view
import spectrum_xor_worlds as env


def _case(root, seed, target, repair=False):
    def load(name):
        return json.loads((root/(name+'.json')).read_bytes())

    data = load(f'batch-{seed}')
    timing = {r['arm']: r['cpu_ns'] for r in load('timing') if r['seed'] == seed}
    for trial, clock in load('ties')['trials']:
        if trial['seed'] == seed:
            label = 'ties_'+trial['arm']
            data[label] = trial
            timing[label] = clock['cpu_ns']
    i = target-1
    tasks = list(env.targets(seed))
    display = review.example(data, tasks, review.sources(seed), i, True)
    if repair:
        if tasks[i].kind != 'unrelated' or data['pair']['rows'][i]['resets'] != 8:
            raise ValueError('Expected a fully measured unrelated layout')
        display = {k: display[k] for k in ('batch', 'target', 'start', 'goal', 'layouts',
                                          'budget', 'packet_bytes', 'rows')}
    for arm, row in display['rows'].items():
        row['cpu_ms'] = (timing[arm]+500_000)//1_000_000
        if repair:
            batch = data[arm]
            available = display['budget']-batch['tuition']-(row['wire']+71)//72-5*len(tasks)
            owners = 2 if arm == 'silent' else 1
            spent = sum(r['resets']-5 for r in batch['rows'][i % owners:i:owners])
            row['spare_before'] = available//owners-spent
    return display


def record(root, choice=None):
    summary = json.loads((root/'summary.json').read_bytes())
    seed, target = choice or summary['example']
    if (seed, target) not in {(w['seed'], w['target']) for w in summary['cases']}:
        raise ValueError('Choose a verified five-reading example from summary.json')
    display = _case(root, seed, target)
    # Show both wins over every solo control separately from clean transfer.
    display['repairs'] = [_case(root, s, t, True) for s, t in ((78535001, 10), (78535002, 11))]
    return display


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--case', type=int, nargs=2, metavar=('SEED', 'TARGET'))
    cli.add_argument('--root', type=Path,
                     default=Path(__file__).resolve().parents[1]/'results/spectrum/share/xor')
    args = cli.parse_args()
    view.build(record(args.root, args.case), args.output)
