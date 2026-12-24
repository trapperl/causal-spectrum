"""Reuse the saved 123 one-step trials and complete the extra-step alternatives."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

import beam124 as beam
import shared_run


prior, training = beam.prior, beam.train
ROOT = training.ROOT
FOLDER = ROOT/'124-guard'
PAIRS = '4793a3f11d8e3aa3db04aadb84e503ff278f9dfe7abff0a88ca1698926af9512'


def _goal(planner, start, truth, field, task, saved):
    depth = task['depth']
    run = prior.old.horizons._execute
    goal = run(start, truth, field, task['requested'], depth)
    if sha256(goal).hexdigest() != task['goal'] or sha256(start).hexdigest() != task['start']:
        raise ValueError('Changed training problem')
    finished = []

    def observe(t, parents, boards):
        left = depth-t-1
        words, children, ranks, _, log = beam.expand(planner, goal, parents, boards, left)
        order = beam.protect(log, ranks)
        keep = order[:8]
        changed = len(set(keep)-set(log[:8]))
        word, board = training._finish(planner, goal, words[keep], children[keep], left)
        finished.append((t, changed, word, board))

    plan = beam.search(planner, goal, depth, observe=observe)
    log = task['scores']['log']
    orders = log['orders'] if 'orders' in log else [pair[0] for pair in log['ranks']]
    if (plan.word != log['chosen'] or orders != plan.orders or
            sha256(plan.prediction).hexdigest() != log['prediction']):
        raise ValueError('Historical first search changed')
    error = int((plan.prediction != goal).sum())
    if not error or error != log['error'] or not np.array_equal(
            run(start, truth, field, plan.word, depth), plan.prediction):
        raise ValueError('Expected a correctly forecast historical miss')
    rows = []
    for step, changed, word, board in finished:
        _, _, _, original, one_error, one_word, _ = saved[depth, step]
        one = run(start, truth, field, one_word, depth)
        two = run(start, truth, field, word, depth)
        if (original != error or int((one != goal).sum()) != one_error
                or not np.array_equal(two, board) or (not changed and word != one_word)):
            raise ValueError('Mismatched paired outcomes')
        rows.append([step, changed, one_word, one_error, word, int((two != goal).sum())])
    return dict(depth=depth, error=error, trace=plan.confidence['trace'], branches=rows)


def _world(job):
    number, w, saved = job
    seed, group = w['seed'], w['group']
    graph = prior.previous.design.frozen()
    src, truth, field = prior.previous._setting(seed, group)
    routes = training.retention122._calibrate(graph, w, src, truth, field)
    start = prior.previous.patches._scenes(seed, number*1000+101, 1)[0]
    planner = prior.Planner(graph, routes, start, None)
    goals = [_goal(planner, start, truth, field, t, saved) for t in w['tasks'][-2:]
             if t['scores']['log']['expected_error']]
    return dict(seed=seed, group=group, goals=goals)


def collect():
    rows = json.loads((ROOT/'123-outcomes'/'pairs.json').read_bytes())
    if shared_run.digest(rows) != PAIRS:
        raise ValueError('Expected the original 123 paired decisions')
    saved = {}
    for row in rows:
        seed, d, t = row[:3]
        saved.setdefault(seed, {})[d, t] = row
    jobs = []
    for folder, digest in training.SOURCES.items():
        source = json.loads((ROOT/folder/'summary.json').read_bytes())['result']
        if shared_run.digest(source) != digest:
            raise ValueError('Changed training source')
        jobs.extend((int(folder[:3]), w, saved[w['seed']]) for w in source['worlds']
                    if w['group'] not in training.HOLDOUT and w['seed'] in saved)
    with ProcessPoolExecutor(max_workers=6) as pool:
        worlds = list(pool.map(_world, jobs))
    if sum(len(g['branches']) for w in worlds for g in w['goals']) != len(rows):
        raise ValueError('Incomplete pairing')
    return dict(sources=training.SOURCES, pairs=PAIRS, excluded=list(training.HOLDOUT), worlds=worlds)


if __name__ == '__main__':
    print(shared_run.encode(collect()).decode())
