"""Audit the frozen transfer scores and export a reproducible example."""
import argparse
import json
from pathlib import Path

import numpy as np

import spectrum
import spectrum_columns as columns
import spectrum_demo as demo
import spectrum_share as learn
import spectrum_share_check as check
import spectrum_share_worlds as env
import spectrum_xor as joint_rule
import spectrum_xor_worlds as both


def bits(board):
    return ''.join(map(str, board.astype('u1').ravel()))


def relation(task):
    return task.links[..., 0] ^ task.links[..., 1]


def sources(seed):
    return [columns._decode(check._train(learn.Station(), env.source(seed, who)))
            for who in 'ab']


def example(data, tasks, masks, i, joint=False):
    pair = data['pair']
    task = tasks[i]
    probe = spectrum._unpack(bytes.fromhex(pair['rows'][i]['probe']), (24, 24))
    prior = [relation(t) for j, t in enumerate(tasks[:i])
             if pair['rows'][j]['resets'] == 8]
    optional = {}
    if joint:
        fallback = joint_rule.Bank(masks[:1], prior)
        optional = dict(composition='xor', fallback=[v.tolist() for v in fallback.patterns])
    rows = {}
    for arm, record in data.items():
        r = record['rows'][i]
        path = demo._replay(task.links, task.start, map(int, r['commands']))
        rows[arm] = dict(resets=record['resets'], here=r['resets'], wire=record['wire'],
                         hits=check.summary(record)['hits'], commands=r['commands'],
                         path=list(map(bits, path)), errors=r['distance'])
    return dict(batch=pair['seed'], target=i+1, layouts=len(tasks), budget=check.BUDGET,
                packet_bytes=pair['wire'], start=bits(task.start), goal=bits(task.goal),
                source_a=bits(masks[0]), source_b=bits(masks[1]), check=bits(probe),
                horizontal=bits(task.links[..., 0]), earlier=list(map(bits, prior)), **optional,
                relation=bits(probe & relation(task)), rows=rows)


def matches(mask, wanted):
    return np.logical_or.reduce([(np.roll(mask, shift, axis=0) == wanted).all(axis=0)
                                 for shift in columns.SHIFTS])


def without(task, row, factor, prior):
    bank = joint_rule.Bank([factor], prior)
    known = np.ones_like(task.links)
    known[..., 1] = spectrum._unpack(bytes.fromhex(row['probe']), (24, 24))
    links, counts = bank.infer(known, task.links & known)
    path = spectrum.Snapshot(links, known, None).forecast(task.start, map(int, row['commands']))
    actual = demo._replay(task.links, task.start, map(int, row['commands']))
    return dict(unsupported=int((counts != 1).sum()), errors=int((path != actual).sum()),
                end=int((path[-1] != task.goal).sum()))


def cases(batch, tasks, masks, joint=False):
    """Count the frozen criterion. Also flag whether older targets suffice."""
    previous = []
    for i, task in enumerate(tasks):
        r = batch['pair']['rows'][i]
        if r['resets'] == 8:
            previous.append(relation(task))
        if (r['kind'] != 'mixed' or r['resets'] != 5 or not r['accepted']
                or any(r[k] for k in ('wrong_signs', 'wrong_cells', 'distance', 'predicted'))):
            continue
        errors = {a: rec['rows'][i]['distance'] for a, rec in batch.items()}
        if not all(errors[a] for a in ('a', 'b', 'silent')):
            continue
        actual = relation(task)
        if joint:
            a_only, b_only = (without(task, r, factor, previous) for factor in masks)
            composed = [np.roll(masks[0], x, axis=0) ^ np.roll(masks[1], y, axis=0)
                        for x in columns.SHIFTS for y in columns.SHIFTS]
            if not (np.array(composed) == actual).all(axis=1).any(axis=0).all():
                raise ValueError('Composite is absent')
            if a_only['errors'] and b_only['errors']:
                yield dict(seed=batch['pair']['seed'], target=i+1, errors=errors,
                           remove_b=a_only, remove_a=b_only)
            continue
        a, b = (matches(source, actual) for source in masks)
        if not (a | b).all() or not (a & ~b).any() or not (b & ~a).any():
            continue
        seen = np.zeros(24, dtype=bool)
        for earlier in previous:
            seen |= matches(earlier, actual)
        yield dict(seed=batch['pair']['seed'], target=i+1, errors=errors,
                   only_a=int((a & ~b).sum()), only_b=int((b & ~a).sum()),
                   still_need_a=int((a & ~b & ~seen).sum()),
                   still_need_b=int((b & ~a & ~seen).sum()), lost_support=r['lost_support'],
                   changed_forecast=r['withdrawal_changes_forecast'])


def totals(batches, timings, arm):
    records = [d[arm] for d in batches]
    scores = [check.summary(d) for d in records]
    stats = {k: sum(s[k] for s in scores) for k in scores[0]}
    stats['by_batch'] = [s['hits'] for s in scores]
    stats['unused'] = len(batches)*check.BUDGET-stats['cost']
    stats['cpu_ns'] = sum(t['cpu_ns'] for t in timings if t['arm'] == arm)
    for key in ('before_bytes', 'after_bytes'):
        stats[key] = [d[key] for d in records]
    rows = [r for d in records for r in d['rows']]
    pair = [r for d in batches for r in d['pair']['rows']]
    stats['pair_only'] = sum(p['distance'] == 0 < r['distance'] for p, r in zip(pair, rows))
    stats['control_only'] = sum(r['distance'] == 0 < p['distance'] for p, r in zip(pair, rows))
    stats['conditions'] = {}
    for kind in ('mixed', 'changed', 'unrelated'):
        trials = [r for r in rows if r['kind'] == kind]
        stats['conditions'][kind] = dict(hits=sum(r['distance'] == 0 for r in trials),
                                        wrong_maps=sum(r['wrong_signs'] > 0 for r in trials),
                                        false_transfers=sum(r['false_transfer'] for r in trials),
                                        extra_reads=sum(r['resets'] - 5 for r in trials))
    return stats


def review(root, joint=False):
    seeds, generate = (check.JOINT, both.targets) if joint else (check.FRESH, env.targets)
    load = lambda p: json.loads((root/p).read_bytes())
    batches = [load(f'batch-{s}.json') for s in seeds]
    timings = load('timing.json')
    result = {a: totals(batches, timings, a) for a in check.ARMS}
    pair = [r for d in batches for r in d['pair']['rows']]
    result['withdrawal'] = dict(layouts=sum(r['lost_support'] > 0 for r in pair),
                                directions=sum(r['lost_support'] for r in pair),
                                changes=sum(r['withdrawal_changes_forecast'] for r in pair))
    wins = []
    for data in batches:
        seed = data['pair']['seed']
        wins.extend(cases(data, list(generate(seed)), sources(seed), joint))
    extra = [w for w in wins if w['errors']['direct']]
    result.update(cases=wins, also_direct=len(extra))
    if not wins:
        return result, None
    winner = (extra or wins)[0]
    seed, i = winner['seed'], winner['target']-1
    result['example'] = [seed, i+1]
    batch = batches[seeds.index(seed)]
    return result, example(batch, list(generate(seed)), sources(seed), i, joint)


def checkpoints(seed, root, export):
    """Package a separate teacher and receiver run after comparing with the trial."""
    path = root/f'batch-{seed}.json'
    trial = json.loads(path.read_bytes())['pair']
    received = json.loads((export/'received.json').read_bytes())
    payload = {k: (export/k).read_bytes() for k in ('A.csb', 'B.csb', 'rule.csr')}
    for k in ('before_bytes', 'after_bytes'):
        received[k] += len(payload['B.csb'])
    if trial != received:
        raise ValueError('Separate run disagrees with the batch')
    a, b = [check._restore(payload[k]) for k in ('A.csb', 'B.csb')]
    if a.received != b.book.world('source').export_rule() or a.received != payload['rule.csr']:
        raise ValueError('Wrong rule for these memories')
    for station, who in zip((a, b), 'ab'):
        check._source_replay(station, 'source', env.source(seed, who), seed,
                             412 if who == 'a' else 414)
    return dict(seed=seed, **{key: value.hex() for key, value in payload.items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('--export', type=Path, help='Folder with both books, packet and received.json')
    cli.add_argument('--xor', action='store_true')
    args = cli.parse_args()
    summary, display = review(args.directory, args.xor)
    print('Qualifying goals', len(summary['cases']), 'also missed by target-only', summary['also_direct'])
    if display:
        print('Example', *summary['example'])
    if args.export:
        if not display:
            cli.error('No qualifying run to export')
        saved = checkpoints(display['batch'], args.directory, args.export)
        saved['composition'] = 'xor' if args.xor else 'mixed'
        check.write(args.directory/'checkpoints.json', saved)
    else:
        check.write(args.directory/'summary.json', summary)
        if display:
            check.write(args.directory/'example.json', display)
