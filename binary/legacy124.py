"""Replay 123's deployed log, 122 and 123 choices with the new module attached."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

import scope_outcomes as prior
import shared_run


SOURCE = 'bdc96fb1dadcbb0d1a5da324560700c3ca0681ddb5e8af4a702795e8d349a6f7'
POLICIES = ('log', 'learned', 'outcome')
EXECUTE = prior.old.horizons._execute


def _source():
    record = json.loads((prior.MODEL.parent/'summary.json').read_bytes())
    if record['sha256'] != SOURCE or shared_run.digest(record['result']) != SOURCE:
        raise ValueError('Expected the published 123 score')
    return record['result']


def _prepare(w):
    prev = prior.previous
    seed = w['seed']
    graph = prev.design.frozen()
    src, truth, field = prev._setting(seed, w['group'])
    routes = prior.train123.retention122._calibrate(graph, w, src, truth, field)
    start = prev.patches._scenes(seed, 123101, 1)[0]
    return graph, routes, start, truth, field


def _verify(task, goal, plans, execute):
    retry = bool(task['scores']['log']['expected_error'])
    if set(plans) != (set(POLICIES) if retry else {'log'}):
        raise ValueError('Unexpected or missing historical pass')
    scores = {}
    for name, plan in plans.items():
        score = plan.score(execute(plan.word), goal, task['requested'])
        # Only the diagnostic signals change. Compare ranks, chosen words,
        # actual and forecast outcomes, rescue/drop records and full work.
        saved = task['scores'][name].copy()
        del score['confidence'], saved['confidence']
        if saved != score:
            raise ValueError('Changed historical search')
        scores[name] = score
    base = scores['log']
    cost = base['transitions']+base['estimates']
    counts = Counter(tasks=1, plans=len(scores), log=base['reached'],
                     retries_per_method=retry, updates_per_method=cost*(1+retry))
    for k in POLICIES[1:]:
        chosen = k if retry and scores[k]['expected_error'] < base['expected_error'] else 'log'
        if chosen != task['selected'][k]:
            raise ValueError('Changed historical selection')
        counts[k] += scores[chosen]['reached']
    return counts


def _world(w):
    import scope_guard as study

    graph, routes, start, truth, field = _prepare(w)
    planner = study.Planner(graph, routes, start, study.load_model())
    totals = Counter()
    for task in w['tasks']:
        depth = task['depth']
        def execute(word):
            return EXECUTE(start, truth, field, word, depth)
        goal = execute(task['requested'])
        if sha256(start).hexdigest() != task['start'] or sha256(goal).hexdigest() != task['goal']:
            raise ValueError('Changed historical task')
        plans = planner.plan(goal, depth, policies=POLICIES)
        totals.update(_verify(task, goal, plans, execute))
    return totals


def run():
    import scope_guard as study

    source = _source()
    totals = Counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(_world, source['worlds']):
            totals.update(row)
    if (totals['tasks'], totals['plans'], totals['log']) != (480, 650, 395):
        raise ValueError('Incomplete historical replay')
    for name in POLICIES[1:]:
        for k, field in [(name, 'goals'), ('updates_per_method', 'updates'),
                         ('retries_per_method', 'retries')]:
            if totals[k] != sum(s['retry_'+name][field] for s in source['stats'].values()):
                raise ValueError('Historical totals disagree')
    return dict(source=SOURCE, model=shared_run.digest(study.load_model()), totals=totals)


if __name__ == '__main__':
    print(shared_run.encode(run()).decode())
