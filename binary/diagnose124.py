"""Retrospective paired analysis of the second decision in 124.

Prefix membership needs the generating word. Only completed board errors
determine success. The planner imports none of these diagnostics.
"""
from collections import Counter
import json
from pathlib import Path

from replay121 import _decode
import shared_run


FOLDER = Path(__file__).resolve().parents[1]/'results/124-guard'
ARMS = ('log', 'learned', 'outcome', 'fixed', 'one', 'same', 'two')
MATCHED = ('same', 'two')


def _orders(task, name):
    """Recover prefixes and check the recorded loss of the generating word."""
    s = task['scores'][name]
    beam, dropped, orders = [0], 0, []
    for t, code in enumerate(s['orders'], 1):
        words = [2*w+b for w in sorted(beam) for b in (0, 1)]
        orders.append(_decode(code, words))
        beam = orders[-1][:8]
        if not dropped and task['requested'] >> (task['depth']-t) not in beam:
            dropped = t
    if len(orders) != task['depth'] or dropped != s['drop'] or beam[0] != s['chosen']:
        raise ValueError('Inconsistent path or completed word')
    return orders


def _case(seed, task):
    """Compare two retries that differ only in how they select at t+1."""
    scores = task['scores']
    t = scores['two']['confidence']['step']
    depth = task['depth']
    if not 4 <= t <= min(19, depth-2) or scores['same']['confidence']['step'] != t:
        raise ValueError('Unmatched intervention steps')
    log, same, two = (_orders(task, k) for k in ('log', *MATCHED))
    if (same[:t] != two[:t] or same[:t-1] != log[:t-1]
            or scores['same']['orders'][t] != scores['two']['log_orders'][t]):
        raise ValueError('Unmatched parents or ranking')
    incoming = set(two[t-1][:8])-set(log[t-1][:8])
    after = set(two[t][:8])
    if len(incoming) != 4 or not incoming <= {word >> 1 for word in after}:
        raise ValueError('Missing protected parent')
    prefix = task['requested'] >> (depth-t)
    drop = scores['log']['drop']
    timing = 'never_dropped' if not drop else 'before' if t < drop else 'after' if t > drop else 'at'
    deployed = {k: scores[task['selected'][k]] for k in ARMS[1:]}
    rescues = [k for k, s in deployed.items() if s['reached'] and not scores['log']['reached']]
    return dict(seed=seed, depth=depth, step=t, timing=timing, log_drop=drop,
                changed=len(after-set(same[t][:8])), incoming=prefix in incoming,
                present=prefix in two[t-1][:8], rescues=rescues,
                drop={k: scores[k]['drop'] for k in MATCHED},
                error={k: scores[k]['error'] for k in MATCHED},
                alternative=[k for k in MATCHED if scores[k]['reached'] and
                             scores[k]['chosen'] != task['requested']])


def _kept(row, policy):
    return not row['drop'][policy] or row['drop'][policy] > row['step']+1


def _counts(rows):
    saved = [r for r in rows if _kept(r, 'two') and not _kept(r, 'same')]
    return dict(retries=len(rows), changed_sets=sum(r['changed'] > 0 for r in rows),
                changed_slots=sum(r['changed'] for r in rows),
                prefix_gains=len(saved), gains_then_lost=sum(bool(r['drop']['two']) for r in saved),
                gains_then_solved=sum(not r['error']['two'] for r in saved),
                prefix_losses=sum(_kept(r, 'same') and not _kept(r, 'two') for r in rows),
                new_hits=sum('two' in r['rescues'] and 'same' not in r['rescues'] for r in rows),
                lost_hits=sum('same' in r['rescues'] and 'two' not in r['rescues'] for r in rows))


def _summary(tasks, rows):
    # Raw retries measure the intervention. Deployment also gates on forecast error.
    arms = {}
    log = [t['scores']['log'] for t in tasks]
    for k in ARMS:
        selected = [t['scores']['log' if k == 'log' else t['selected'][k]] for t in tasks]
        arms[k] = dict(goals=sum(s['reached'] for s in selected), error=sum(s['error'] for s in selected),
                       gains=sum(s['reached'] and not b['reached'] for s, b in zip(selected, log)),
                       losses=sum(b['reached'] and not s['reached'] for s, b in zip(selected, log)))
    raw = {}
    for k in MATCHED:
        raw[k] = dict(kept_next=sum(_kept(r, k) for r in rows),
                      immediate_loss=sum(r['drop'][k] == r['step']+1 for r in rows),
                      later_loss=sum(r['drop'][k] > r['step']+1 for r in rows),
                      kept_end=sum(not r['drop'][k] for r in rows),
                      solved=sum(r['error'][k] == 0 for r in rows),
                      alternative_words=sum(k in r['alternative'] for r in rows),
                      error=sum(r['error'][k] for r in rows))
    hits = [r['rescues'] for r in rows if 'two' in r['rescues']]
    return dict(**_counts(rows), protected=arms, raw=raw,
                present=sum(r['present'] for r in rows), incoming=sum(r['incoming'] for r in rows),
                sibling_only=sum(r['incoming'] and not _kept(r, 'two') for r in rows),
                overlap={k: sum(k in group for group in hits) for k in ARMS[1:-1]},
                new_vs_122_123=sum(not {'learned', 'outcome'}.intersection(group) for group in hits),
                unique=sum(len(group) == 1 for group in hits),
                timing=Counter(r['timing'] for r in rows),
                by_step={str(t): _counts([r for r in rows if r['step'] == t])
                         for t in sorted({r['step'] for r in rows})})


def run(record):
    r = record['result']
    if record['study'] != 124 or record['sha256'] != shared_run.digest(r):
        raise ValueError('Expected an intact 124 record')
    tasks = [t for w in r['worlds'] for t in w['tasks']]
    rows = [_case(w['seed'], t) for w in r['worlds'] for t in w['tasks']
            if t['scores']['log']['expected_error']]
    by_depth = {}
    for d in (8, 16, 24, 32):
        summary = _summary([t for t in tasks if t['depth'] == d], [x for x in rows if x['depth'] == d])
        for k, counts in summary['protected'].items():
            if any(r['stats'][str(d)][k][name] != n for name, n in counts.items()):
                raise ValueError('Protected totals disagree')
        by_depth[str(d)] = summary
    long = _summary([t for t in tasks if t['depth'] >= 24], [x for x in rows if x['depth'] >= 24])
    return dict(source=record['sha256'], long=long, by_depth=by_depth, cases=rows)


if __name__ == '__main__':
    print(json.dumps(run(json.loads((FOLDER/'summary.json').read_bytes())),
                     sort_keys=True, separators=(',', ':')))
