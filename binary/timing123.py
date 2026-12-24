"""Retrospective timing of single changes and exact paired tail counts for 123."""
from collections import Counter
import json

import replay123
import shared_run


def sign_tail(differences):
    """Flip one sign per nonzero world, preserving dependence between horizons."""
    counts = Counter({0: 1})
    for x in differences:
        if x:
            nxt = Counter()
            for score, n in counts.items():
                nxt[score+x] += n
                nxt[score-x] += n
            counts = nxt
    observed = sum(differences)
    return dict(net=observed, at_least=sum(n for s, n in counts.items() if s >= observed),
                assignments=sum(counts.values()))


def _drop(task):
    log = task['scores']['log']
    parents = [0]
    for t, code in enumerate(log['orders'], 1):
        words = [2*w+b for w in sorted(parents) for b in (0, 1)]
        order = replay123._decode(code, words)
        rank = 1+order.index(task['requested'] >> (task['depth']-t))
        if rank > 8:
            if t != log['drop']:
                raise ValueError('First loss mismatch')
            return t, rank
        parents = order[:8]
    raise ValueError('Expected generating path to have dropped')


def _case(w, task, name):
    original = task['scores']['log']
    arm = task['scores'][name]
    drop, position = _drop(task)
    changes = [j for j, (a, b) in enumerate(zip(arm['orders'], arm['log_orders'], strict=True), 1)
               if a != b]
    if len(changes) > 1:
        raise ValueError('Expected a single intervention at most')
    when = changes[0] if changes else 0
    prefix = when-1 if when else task['depth']
    if arm['orders'][:prefix] != original['orders'][:prefix]:
        raise ValueError('Divergence before the switch')
    if bool(arm['saved']) != (when == drop and position <= 12):
        raise ValueError('Direct rescue mismatch')
    timing = 'none' if not when else 'before' if when < drop else 'after' if when > drop else 'at'
    alternatives = [k for k in replay123.ARMS[1:] if task['scores'][k]['reached']]
    return dict(seed=w['seed'], group=w['group'], depth=task['depth'], step=when, timing=timing,
                first_loss=drop, rank=position, log_error=original['error'], retry_error=arm['error'],
                direct=bool(arm['saved']), next_loss=arm['drop'], hit=arm['reached'],
                same_word=arm['original'], solved_by=alternatives)


def run(record):
    r = record['result']
    if record['study'] != 123 or record['sha256'] != shared_run.digest(r):
        raise ValueError('Expected an intact 123 record')
    worlds = r['worlds']
    misses = [(w, t) for w in worlds for t in w['tasks'] if not t['scores']['log']['reached']]
    details = {}
    for name in ('outcome', 'scheduled'):
        rows = [_case(w, t, name) for w, t in misses]
        long = [row for row in rows if row['depth'] >= 24]
        direct = [row for row in long if row['direct']]
        details[name] = dict(rows=rows, timing=Counter(row['timing'] for row in long),
                             switches=Counter(str(row['step']) for row in long), direct=len(direct),
                             direct_hits=sum(row['hit'] for row in direct),
                             immediate_losses=sum(row['next_loss'] == row['step']+1 for row in direct),
                             earlier_hits=sum(row['hit'] and row['timing'] == 'before' for row in long))
    comparisons = {}
    for k in replay123.ARMS[1:-1]:
        def result(t, name):
            return int(t['scores'][t['selected'][name]]['reached'])
        diff = [sum(result(t, 'outcome')-result(t, k) for t in w['tasks'][-2:]) for w in worlds]
        comparisons[k] = sign_tail(diff)
    return dict(source=record['sha256'], long_tails=comparisons, **details)


if __name__ == '__main__':
    record = json.loads((replay123.FOLDER/'summary.json').read_bytes())
    print(json.dumps(run(record), sort_keys=True, separators=(',', ':')))
