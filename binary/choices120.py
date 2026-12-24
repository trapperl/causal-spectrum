"""Exploratory 120 replay. Change just the ranking at the first lost prefix."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import scope_horizons as study


ROOT = Path(__file__).resolve().parents[1]/'results/120-horizons'
RULES = ('cells', 'learned', 'log')


def _candidates(planner, words, depth):
    # Evaluate the exact same children for every replacement ranking.
    boards = np.repeat(planner.start[None], len(words), axis=0)
    for bit in reversed(range(depth)):
        cmd = (words >> bit) & 1
        for b in (0, 1):
            use = cmd == b
            if use.any():
                boards[use] = study.beam.step._advance(
                    planner.tables[b], boards[use], planner.routes[b], b)
    return boards


def _rerank(planner, task, goal, name):
    trace = task['scores'][name]
    depth = task['depth']
    t = trace['drop']
    if not 1 < t < depth:
        raise ValueError('Expected a lost interior prefix')
    parents = np.array(trace['kept'][t-2], dtype=np.int64)
    words = np.concatenate([2*parents, 2*parents+1])
    children = _candidates(planner, words, t)
    pred = planner.flow.project(children, depth-t)
    loss = study.beam._criteria(pred, goal == 1, depth-t+1, planner.model)
    wanted = task['requested'] >> (depth-t)
    ranks = {}
    for k, v in loss.items():
        order = np.lexsort((words, v))
        ranked = words[order].tolist()
        if k == name and ranked[:8] != trace['kept'][t-1]:
            raise ValueError('Ranking replay changed the original survivor set')
        ranks[k] = ranked.index(wanted)+1
    if ranks[name] <= 8:
        raise ValueError('Incorrect recorded first loss')
    return dict(step=t, remaining=depth-t, ranks=ranks)


def run(record):
    r = record['result']
    if record['study'] != 120 or study.shared_run.digest(r) != record['sha256']:
        raise ValueError('Expected intact study')
    graph = study.previous.design.frozen()
    model = json.loads(study.MODEL.read_bytes())
    rows = []
    for w in r['worlds']:
        seed = w['seed']
        src, truth, field = study.previous._setting(seed, w['group'])
        c = study.previous._calibrate(seed, w['group'], graph, src, truth, field)
        maps = study.previous._models(
            graph, c, lambda b, x: study.previous.world.step(x, field, truth[b]))[0]
        if sha256(maps['safe'].astype('<i4').tobytes()).hexdigest() != w['routes']:
            raise ValueError('Different inferred routes')
        start = study.previous.patches._scenes(seed, 120101, 1)[0]
        planner = study.beam.Planner(graph, maps['safe'], start, model)
        for task in w['tasks'][-2:]:
            d = task['depth']
            goal = study._execute(start, truth, field, task['requested'], d)
            if sha256(goal).hexdigest() != task['goal']:
                raise ValueError('Different goal')
            for k in RULES:
                if task['scores'][k]['drop']:
                    rows.append(dict(seed=seed, depth=d, method=k,
                                     **_rerank(planner, task, goal, k)))
    counts = {}
    for k in RULES:
        selected = [x for x in rows if x['method'] == k]
        counts[k] = dict(lost=len(selected), kept_by={
            other: sum(x['ranks'][other] <= 8 for x in selected)
            for other in (*RULES, 'equal', 'region4', 'region12')})
    return dict(source=record['sha256'], counts=counts, rows=rows)


if __name__ == '__main__':
    print(json.dumps(run(json.loads((ROOT/'summary.json').read_bytes())),
                     sort_keys=True, separators=(',', ':')))
