"""Replay 124's paid searches and check the old planners on separate goals.

Use the recorded gap values and marginal orders to verify timing and selection.
The study runner separately regenerates the marginal projections and gaps.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json

import numpy as np

import replay120 as search
import replay123 as prior
import scope_outcomes as old
import trace124


FOLDER = prior.FOLDER.parent/'124-guard'
ARMS = ('log', 'learned', 'outcome', 'fixed', 'one', 'same', 'two')
DEPTHS = prior.DEPTHS
worlds, flat = prior.worlds, prior.flat


def _guarded(code, parents):
    """Keep the first child of each newly promoted parent and fill in log order."""
    promoted = set(parents[1::2])
    sorted_parents = sorted(parents)
    best = {}
    for digit in code:
        parent = sorted_parents[int(digit, 16)//2]
        if parent in promoted:
            best.setdefault(parent, digit)
    keep = set(best.values())
    for digit in code:
        if len(keep) < 8:
            keep.add(digit)
    return ''.join(c for c in code if c in keep)+''.join(c for c in code if c not in keep)


def _schedule(name, score, depth, fixed):
    t = score['confidence']['step']
    if type(t) is not int or not 4 <= t <= min(19, depth-2) or (name == 'fixed' and t != fixed):
        raise ValueError('Invalid intervention step')
    expected = score['log_orders'].copy()
    code = expected[t-1]
    expected[t-1] = ''.join(a+b for a, b in zip(code[:8], code[8:], strict=True))
    if name in ('fixed', 'two'):
        expected[t] = _guarded(expected[t], score['kept'][t-1])
    if score['orders'] != expected:
        raise ValueError('Incorrect intervention or protected child order')


def _timing(trace, error, depth, weights):
    """Share the feature definition. Check the integer score and earliest tie independently."""
    rows = [(t, trace124.features(trace, error, depth, t)) for t in range(4, min(19, depth-2)+1)]
    def best(w):
        return min((-sum(v*b for v, b in zip(x, w, strict=True)), t) for t, x in rows)[1]
    return {k: best(weights[k]) for k in ('one', 'two')}


def _trace(task, model):
    depth, scores = task['depth'], task['scores']
    paid = bool(scores['log']['expected_error'])
    if set(scores) != (set(ARMS) if paid else {'log'}):
        raise ValueError('Missing or uncharged retry')
    seen, expanded, leaves = {}, {}, {}
    for name, score in scores.items():
        # The old decoder checks candidate ancestry, shared orders, direct rescues,
        # and 123's stopping rule schedule. The four new schedules are checked here.
        kind = name if name in ARMS[:3] else 'retry'
        full, leaves[name] = prior._trace(score, kind, depth, task['requested'], seen)
        expanded[name] = full
        if name in ARMS[3:]:
            _schedule(name, full, depth, model['fixed'][str(depth)])
    if paid and scores['same']['confidence']['step'] != scores['two']['confidence']['step']:
        raise ValueError('Timing control changed step')
    trace = scores['log']['confidence']['trace']
    if len(trace) != depth-1:
        raise ValueError('Incomplete first-pass trace')
    for (gap, count), kept in zip(trace, expanded['log']['kept'][:-1], strict=True):
        if (type(gap) is not int or not 0 <= gap <= 65535 or type(count) is not int
                or count != len({w >> 1 for w in kept})):
            raise ValueError('Invalid gap or parent count')
    if paid:
        times = _timing(trace, scores['log']['expected_error'], depth, model['weights'])
        if any(scores[k]['confidence']['step'] != t for k, t in times.items()):
            raise ValueError('Inconsistent fitted timing')
    return expanded, leaves


def _task(task, start, truth, inferred, word, model):
    depth = task['depth']
    expanded, leaves = _trace(task, model)
    exact = np.array_equal(truth, inferred)
    checked = search._task(dict(task, scores=expanded), start, truth, word, exact)
    goal = search._endpoint(start, truth, depth, task['requested'])
    predictions = prior._leaves(start, inferred, depth, set().union(*leaves.values()))
    errors = {w: int((board != goal).sum()) for w, board in predictions.items()}
    expected = {}
    for name, order in leaves.items():
        if order != sorted(order, key=lambda w: (errors[w], w)):
            raise ValueError('Incorrect terminal ranking or tie break')
        best, s = order[0], expanded[name]
        expected[name] = errors[best]
        if (type(s['expected_error']) is not int or s['expected_error'] != errors[best]
                or s['prediction'] != sha256(predictions[best]).hexdigest()):
            raise ValueError('Incorrect endpoint forecast')
        if not exact:
            actual = search._endpoint(start, truth, depth, best)
            if s['model_error'] != int((predictions[best] != actual).sum()):
                raise ValueError('Incorrect forecast error')
    choices = {k: k if expected['log'] and expected[k] < expected['log'] else 'log' for k in ARMS[1:]}
    if choices != task['selected']:
        raise ValueError('Wrong protected choice')
    totals = {}
    for name in ARMS:
        result = checked[choices.get(name, 'log')]
        change = result['reached']-checked['log']['reached']
        retries = int(name != 'log' and expected['log'] != 0)
        totals[name] = dict(goals=result['reached'], error=result['error'], gains=max(change, 0),
                            losses=max(-change, 0), retries=retries,
                            updates=(1+retries)*search._budget(depth))
    return totals


def _retention(seed, graph, routes, truth, field, planner, model):
    """Compare unaffected paths and force all retries on a different eight-step task."""
    board = worlds.patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=worlds.world.STEPS, dtype='u1')
    before = worlds.old.stencil.forecast(graph, routes, board, cmds)
    start = worlds.patches._scenes(seed, 124201, 1)[0]
    word = int(np.random.default_rng([seed, 124202]).integers(256))
    goal = prior.original.horizons._execute(start, truth, field, word, 8)
    inputs = (graph[1], routes, start, goal)
    originals = [x.copy() for x in inputs]
    control = old.base.Planner(graph, routes, start, old.base.load_model()).plan(goal, 8, ARMS[:2])
    reference = old.Planner(graph, routes, start, old.load_model()).plan(goal, 8, ARMS[:3])
    attached = planner(graph, routes, start, model).plan(goal, 8, ARMS, force=True)
    detached = planner(graph, routes, start, None).plan(goal, 8, ['log'])['log']
    if graph[1].flags.writeable or any(not np.array_equal(a, b) for a, b in zip(inputs, originals)):
        raise ValueError('Planning changed input data or graph')
    after = worlds.old.stencil.forecast(graph, routes, board, cmds)
    left, right = worlds.world.score(field, truth, board, cmds, [before, after])['errors']
    counts = dict(identical_paths=int(np.all(before == after, axis=(0, 2, 3)).sum()),
                  exact_before=left.count(0), exact_after=right.count(0),
                  lost_paths=sum(x == 0 and y != 0 for x, y in zip(left, right, strict=True)),
                  detached_log=int(prior.retention._same_plan(reference['log'], detached)))
    for study, plans in ((122, control), (123, reference)):
        for name, p in plans.items():
            a = attached[name]
            counts[f'identical_{study}_{name}'] = int(prior.retention._same_plan(p, a)
                                                       and p.orders == a.orders and p.log_orders == a.log_orders)
    for name in ('log', 'two'):
        p = attached[name]
        actual = prior.original.horizons._execute(start, truth, field, p.word, 8)
        counts[name+'_hit'] = int(np.array_equal(actual, goal))
        counts[name+'_forecast'] = int(np.array_equal(actual, p.prediction))
    return counts


def _world(w, planner, model):
    n = w['seed']
    graph = worlds.design.frozen()
    src, truth, field = worlds._setting(n, w['group'])
    learned = prior.retention._calibrate(graph, w, src, truth, field)
    routes = np.stack([flat._addresses(t)[field.ravel(), flat.SITES] for t in truth])
    if int((routes != learned).sum()) != w['wrong']:
        raise ValueError('Flat route replay disagrees')
    start = flat.patches._scenes(n, 124101, 1)[0]
    word = int(np.random.default_rng([n, 124102]).integers(1 << 32))
    scores = {str(t['depth']): _task(t, start, routes, learned, word, model)
              for t in w['tasks']}
    row = _retention(n, graph, learned, truth, field, planner, model)
    row['exact_maps'] = int(not w['wrong'] and not w['provisional'])
    return n, scores, row


def audit(record, planner, model):
    r = record['result']
    seed = 15400124 if r['pilot'] else 22400000
    groups = worlds.GROUPS*(2 if r['pilot'] else 20)
    if (record['study'] != 124 or record['module'] != 'guard' or type(r['pilot']) is not bool
            or r['seed'] != seed or len(r['worlds']) != len(groups)
            or flat._digest(r) != record['sha256'] or flat._digest(r['worlds']) != r['digest']):
        raise ValueError('Expected an intact study 124')
    local = worlds.certify118.audit(worlds.design.frozen())
    totals = {str(d): {k: Counter() for k in ARMS} for d in DEPTHS}
    counts, changes = Counter(), []
    for i, (w, group) in enumerate(zip(r['worlds'], groups, strict=True)):
        if (w['seed'] != seed+i or w['group'] != group or tuple(t['depth'] for t in w['tasks']) != DEPTHS):
            raise ValueError('World or horizon order changed')
    check = partial(_world, planner=planner, model=model)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n, scores, row in pool.map(check, r['worlds']):
            for d, results in scores.items():
                for name, metrics in results.items():
                    totals[d][name].update(metrics)
            counts.update(row)
            if (row['identical_paths'] != 2 or not row['detached_log']
                    or any(not v for k, v in row.items() if k.startswith('identical_1'))):
                changes.append(n)
    for d, policies in totals.items():
        for name, metrics in policies.items():
            if any(r['stats'][d][name][k] != v for k, v in metrics.items()):
                raise ValueError('Replay disagrees with reported totals')
    return dict(source=record['sha256'], pilot=r['pilot'], worlds=len(groups),
                forecasts_checked=sum(len(t['scores']) for w in r['worlds'] for t in w['tasks']),
                totals=totals,
                retention=dict(local=local, path_length=worlds.world.STEPS, totals=counts, changed=changes))


if __name__ == '__main__':
    import scope_guard as study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    source = FOLDER/('pilot.json' if args.pilot else 'summary.json')
    print(json.dumps(audit(json.loads(source.read_bytes()), study.Planner, study.load_model()),
                     sort_keys=True, separators=(',', ':')))
