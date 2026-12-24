"""Verify experiment 120 with flat sender counts and recorded prefix lists.

No fitted predictor or beam planner is called here. Exact route tables can
be recovered from the true map and verified against the stored digest. When
a map differs, only the actual outcome and structural trace can be checked.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import replay_repair115 as flat
import scope_counter as previous


DEPTHS = (8, 16, 24, 32)
REQUIRED = {'cells', 'region4', 'region12', 'equal', 'learned', 'early', 'both'}


def _budget(depth):
    """Per parent count two children, each advanced and then projected."""
    return 2*sum(min(8, 1 << i)*(depth-i) for i in range(depth))


def _trace(score, depth, requested):
    if len(score['kept']) != depth:
        raise ValueError('Missing beam depth')
    parents = {0}
    transitions = estimates = drop = 0
    for i, words in enumerate(score['kept'], 1):
        leaves = 2*len(parents)
        transitions += leaves
        estimates += leaves*(depth-i)
        if (not words or len(words) != len(set(words))
                or any(type(w) is not int or w >> 1 not in parents for w in words)):
            raise ValueError('Invalid beam ancestry or duplicate word')
        parents = set(words)
        if not drop and requested >> (depth-i) not in parents:
            drop = i
    if type(score['chosen']) is not int or words[0] != score['chosen'] or drop != score['drop']:
        raise ValueError('Selected word or first discarded depth disagrees')
    if ((score['transitions'], score['estimates'], score['leaves'])
            != (transitions, estimates, leaves) or transitions+estimates != _budget(depth)):
        raise ValueError('Incorrect work or unequal search budget')
    return drop


def _endpoint(start, routes, depth, word):
    board = start.reshape(1, -1)
    for j in reversed(range(depth)):
        board = flat._step(board, routes[(word >> j) & 1])[0]
    return board


def _task(task, start, routes, full_word, exact):
    depth = task['depth']
    requested = full_word >> (32-depth)
    goal = _endpoint(start, routes, depth, requested)
    if (task['requested'] != requested or task['start'] != sha256(start).hexdigest()
            or task['goal'] != sha256(goal).hexdigest()):
        raise ValueError('Incorrect task or requested outcome')
    outcomes = {requested: goal}
    verified = {}
    for name, s in task['scores'].items():
        drop = _trace(s, depth, requested)
        chosen = s['chosen']
        if chosen not in outcomes:
            outcomes[chosen] = _endpoint(start, routes, depth, chosen)
        actual = outcomes[chosen]
        error = int((actual != goal).sum())
        if (s['error'] != error or s['reached'] != (error == 0)
                or s['original'] != (chosen == requested)):
            raise ValueError('Incorrect selected outcome')
        if exact and (s['prediction'] != sha256(actual).hexdigest()
                      or s['model_error'] != 0 or s['expected_error'] != error):
            raise ValueError('Forecast disagrees with an exact map')
        verified[name] = dict(reached=int(not error), original=int(chosen == requested),
                              discarded=int(drop > 0), error=error, transitions=s['transitions'],
                              estimates=s['estimates'], leaves=s['leaves'])
    return verified


def audit(record):
    r = record['result']
    seed = 15400120 if r['pilot'] else 22000000
    groups = previous.GROUPS*(2 if r['pilot'] else 12)
    worlds = r['worlds']
    if (record['study'] != 120 or r['seed'] != seed or len(worlds) != len(groups)
            or flat._digest(r) != record['sha256'] or flat._digest(worlds) != r['digest']):
        raise ValueError('Expected an intact study 120')
    names = set(worlds[0]['tasks'][0]['scores'])
    if not REQUIRED <= names:
        raise ValueError('Missing planner')
    totals = {str(d): {name: Counter() for name in sorted(names)} for d in DEPTHS}
    checked = 0
    for i, (w, g) in enumerate(zip(worlds, groups, strict=True)):
        n = seed+i
        if (w['seed'] != n or w['group'] != g
                or tuple(t['depth'] for t in w['tasks']) != DEPTHS):
            raise ValueError('World or horizon order changed')
        _, truth, field = previous._setting(n, g)
        routes = np.stack([flat._addresses(t)[field.ravel(), flat.SITES] for t in truth])
        exact = sha256(routes.astype('<i4')).hexdigest() == w['routes']
        if not 0 <= w['wrong'] <= routes.size or exact != (w['wrong'] == 0):
            raise ValueError('Route table or exactness disagrees')
        checked += int(exact)
        start = flat.patches._scenes(n, 120101, 1)[0]
        word = int(np.random.default_rng([n, 120102]).integers(1 << 32))
        for task in w['tasks']:
            if set(task['scores']) != names:
                raise ValueError('Inconsistent task policies')
            results = _task(task, start, routes, word, exact)
            for name, scores in results.items():
                totals[str(task['depth'])][name].update(scores)
    return dict(pilot=r['pilot'], worlds=len(worlds), exact_routes=checked,
                programs=len(worlds)*len(DEPTHS)*len(names),
                forecasts_checked=checked*len(DEPTHS)*len(names), totals=totals)


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[1]/'results/120-horizons'
    print(json.dumps([audit(json.loads((folder/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
