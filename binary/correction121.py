"""Post-score diagnostic. Force a single correct choice, then let log search finish.

Uses the generating word once, so this is a diagnostic, never a planner score.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import choices120
import replay121
import scope_disagreement as study


FOLDER = Path(__file__).resolve().parents[1]/'results/121-disagreement'


def _first(task):
    d, target = task['depth'], task['requested']
    s = task['scores']['log']
    t = s['drop']
    if s['reached'] or not 4 <= t < d:
        raise ValueError('Expected a missed goal with an interior drop')
    trace, _, _ = replay121._trace('log', s, d, target, {})
    children = [2*w+b for w in sorted(trace['kept'][t-2]) for b in (0, 1)]
    log, cells = [replay121._decode(x, children) for x in s['ranks'][t-1]]
    prefix = target >> (d-t)
    if prefix in log[:8] or prefix not in log or log[:8] != trace['kept'][t-1]:
        raise ValueError('First loss does not match the recorded rankings')
    info = dict(step=t, remaining=d-t, log_rank=log.index(prefix)+1, cell_rank=cells.index(prefix)+1,
                disputed=set(log[:8]) != set(cells[:8]))
    return info, log[:7]+[prefix]


def _finish(planner, goal, depth, t, keep):
    """No target word here. Continue from the forced eight, scoring every child."""
    parents = np.array(keep, dtype=np.int64)
    boards = choices120._candidates(planner, parents, t)
    history = []
    for j in range(t+1, depth+1):
        words = np.concatenate([2*parents, 2*parents+1])
        children = np.concatenate([study.previous.flow._advance(
            planner.tables[b], boards, planner.routes[b], b) for b in (0, 1)])
        if j == depth:
            loss = (children != goal).sum((1, 2))
        else:
            pred = planner.flow.project(children, depth-j)
            prob = np.where(goal == 1, pred, 1.-pred)
            loss = -np.log(np.clip(prob, study.FLOOR, 1.)).sum((1, 2))
        select = np.lexsort((words, loss))[:8]
        parents, boards = words[select], children[select]
        history.append(parents.tolist())
    return int(parents[0]), boards[0], history


def run(record):
    r = record['result']
    if record['study'] != 121 or study.shared_run.digest(r) != record['sha256']:
        raise ValueError('Expected an intact study 121')
    graph = study.previous.design.frozen()
    rows = []
    for w in r['worlds']:
        missed = [t for t in w['tasks'][-2:] if not t['scores']['log']['reached']]
        if not missed:
            continue
        seed = w['seed']
        src, truth, field = study.previous._setting(seed, w['group'])
        c = study.previous._calibrate(seed, w['group'], graph, src, truth, field)
        maps = study.previous._models(
            graph, c, lambda b, x: study.previous.world.step(x, field, truth[b]))[0]
        if sha256(maps['safe'].astype('<i4').tobytes()).hexdigest() != w['routes']:
            raise ValueError('Different inferred routes')
        start = study.previous.patches._scenes(seed, 121101, 1)[0]
        planner = study.Planner(graph, maps['safe'], start)
        for task in missed:
            d, target = task['depth'], task['requested']
            goal = study.horizons._execute(start, truth, field, target, d)
            if sha256(goal).hexdigest() != task['goal'] or sha256(start).hexdigest() != task['start']:
                raise ValueError('Goal or start changed')
            info, keep = _first(task)
            chosen, pred, hist = _finish(planner, goal, d, info['step'], keep)
            actual = study.horizons._execute(start, truth, field, chosen, d)
            if not np.array_equal(pred, actual):
                raise ValueError('Incorrect endpoint forecast')
            second = next((j for j, words in enumerate(hist, info['step']+1)
                           if target >> (d-j) not in words), 0)
            rows.append(dict(seed=seed, depth=d, **info, chosen=chosen, second=second,
                             original=chosen == target, hit=bool(np.array_equal(actual, goal))))
    groups = {'all': rows, '24': [x for x in rows if x['depth'] == 24],
              '32': [x for x in rows if x['depth'] == 32],
              'cells_keep': [x for x in rows if x['cell_rank'] <= 8],
              'both_drop': [x for x in rows if x['cell_rank'] > 8],
              'rank_nine': [x for x in rows if x['log_rank'] == 9],
              'rank_last': [x for x in rows if x['log_rank'] == 16]}
    return dict(source=record['sha256'], rows=rows, groups={
        k: dict(misses=len(v), hits=sum(x['hit'] for x in v),
                second_drop=sum(x['second'] != 0 for x in v)) for k, v in groups.items()})


if __name__ == '__main__':
    print(json.dumps(run(json.loads((FOLDER/'summary.json').read_bytes())),
                     sort_keys=True, separators=(',', ':')))
