"""Check 123's recorded searches with flat proposal counts and test retention.

Intermediate permutations are inputs here. The study audit separately
regenerates them. No ranker is called when checking the scored goals.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

import replay120 as prior
from replay121 import _decode
import replay_repair115 as flat
import retention122 as retention
import scope_disagreement as original
import scope_retain as prior_planner


FOLDER = Path(__file__).resolve().parents[1]/'results/123-outcomes'
ARMS = ('log', 'floor', 'fixed', 'scheduled', 'learned', 'outcome')
PREVIOUS = ('log', 'floor', 'learned')
DEPTHS = prior.DEPTHS
worlds = original.previous


def _trace(score, name, depth, requested, seen):
    if len(score['orders']) != depth or len(score['log_orders']) != depth:
        raise ValueError('Incorrect trace length')
    parents, kept = [0], []
    saved = cut = 0
    switched = False
    for t, (own, log) in enumerate(zip(score['orders'], score['log_orders'], strict=True), 1):
        children = tuple(2*w+b for w in sorted(parents) for b in (0, 1))
        ranked, baseline = _decode(own, children), _decode(log, children)
        if seen.setdefault((t, children), log) != log or (name == 'log' and own != log):
            raise ValueError('Inconsistent log ranking')
        if name in ('fixed', 'scheduled', 'outcome'):
            eligible = 4 <= t <= 19 and t < depth
            if name == 'outcome':
                if own != log and (switched or not eligible):
                    raise ValueError('Unexpected or repeated outcome switch')
                take = own != log
                switched |= take
            else:
                take = eligible and (name == 'fixed' or t == 7)
            expected = baseline
            if take:
                expected = [w for pair in zip(baseline[:8], baseline[8:], strict=True) for w in pair]
            if ranked != expected:
                raise ValueError('Invalid cutoff schedule')
        if t == depth and own != log:
            raise ValueError('Inconsistent terminal order')
        parents = ranked[:8]
        kept.append(parents)
        prefix = requested >> (depth-t)
        saved += prefix in parents and prefix not in baseline[:8]
        cut += prefix not in parents and prefix in baseline[:8]
    if (score['saved'], score['cut']) != (saved, cut):
        raise ValueError('Incorrect rescue or displacement count')
    return dict(score, kept=kept), ranked


def _leaves(start, routes, depth, words):
    """Execute every distinct prefix once, using only the decoded finalists."""
    boards = {0: start.reshape(1, -1)}
    for shift in reversed(range(depth)):
        prefixes = {w >> shift for w in words}
        boards = {p: flat._step(boards[p >> 1], routes[p & 1])[0] for p in prefixes}
    return boards


def _task(task, start, truth, inferred, word):
    depth, scores = task['depth'], task['scores']
    if set(scores) != set(ARMS):
        raise ValueError('Missing or unexpected policy')
    if depth == 32:
        gap = scores['log']['confidence']['margin']
        if not math.isfinite(gap) or gap < 0:
            raise ValueError('Invalid log margin')
    seen, expanded, leaves = {}, {}, {}
    for name, score in scores.items():
        expanded[name], leaves[name] = _trace(score, name, depth, task['requested'], seen)
    # Check ancestry, chosen words, work and realized outcomes against true routes.
    exact = np.array_equal(truth, inferred)
    checked = prior._task(dict(task, scores=expanded), start, truth, word, exact)
    # The forecast and gate must instead use the learned routes, even if wrong.
    goal = prior._endpoint(start, truth, depth, task['requested'])
    predictions = _leaves(start, inferred, depth, set().union(*leaves.values()))
    errors = {w: int((board != goal).sum()) for w, board in predictions.items()}
    expected = {}
    for name, ranked in leaves.items():
        if ranked != sorted(ranked, key=lambda w: (errors[w], w)):
            raise ValueError('Incorrect terminal ranking or tie break')
        best = ranked[0]
        s = scores[name]
        expected[name] = errors[best]
        if (type(s['expected_error']) is not int or s['expected_error'] != errors[best]
                or s['prediction'] != sha256(predictions[best]).hexdigest()):
            raise ValueError('Incorrect endpoint forecast')
        if not exact:
            actual = prior._endpoint(start, truth, depth, best)
            if s['model_error'] != int((predictions[best] != actual).sum()):
                raise ValueError('Incorrect forecast error')
    choices = {k: k if expected[k] < expected['log'] else 'log' for k in ARMS[1:]}
    if choices != task['selected']:
        raise ValueError('Wrong protected choice')

    def metrics(name, retries):
        result = checked[name]
        change = result['reached']-checked['log']['reached']
        return dict(goals=result['reached'], error=result['error'], gains=max(change, 0),
                    losses=max(-change, 0), retries=retries, updates=(1+retries)*prior._budget(depth))

    totals = {k: metrics(k, 0) for k in ARMS}
    for k, choice in choices.items():
        row = metrics(choice, int(expected['log'] > 0))
        totals['retry_'+k] = dict(**row, replaced=int(choice != 'log'))
    return totals


def _retention(seed, graph, routes, truth, field, planner, model):
    """Compare two complementary paths and a separate eight-step goal."""
    board = worlds.patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=worlds.world.STEPS, dtype='u1')
    before = worlds.old.stencil.forecast(graph, routes, board, cmds)
    start = worlds.patches._scenes(seed, 123201, 1)[0]
    word = int(np.random.default_rng([seed, 123202]).integers(256))
    goal = original.horizons._execute(start, truth, field, word, 8)
    inputs = (graph[1], routes, start, goal)
    originals = [x.copy() for x in inputs]
    legacy = original.Planner(graph, routes, start).plan(goal, 8, ['log'])['log']
    prior_plans = prior_planner.Planner(graph, routes, start, prior_planner.load_model()).plan(goal, 8, PREVIOUS)
    joint = planner(graph, routes, start, model).plan(goal, 8, ARMS)
    detached = planner(graph, routes, start, None).plan(goal, 8, ['log'])['log']
    if graph[1].flags.writeable or any(not np.array_equal(x, y) for x, y in zip(inputs, originals)):
        raise ValueError('Planning changed the graph, routes, start or goal')
    after = worlds.old.stencil.forecast(graph, routes, board, cmds)
    left, right = worlds.world.score(field, truth, board, cmds, [before, after])['errors']
    counts = dict(identical_paths=int(np.all(before == after, axis=(0, 2, 3)).sum()),
                  exact_before=left.count(0), exact_after=right.count(0),
                  lost_paths=sum(x == 0 and y != 0 for x, y in zip(left, right, strict=True)),
                  identical_121=int(retention._same_plan(legacy, joint['log'])),
                  detached_log=int(retention._same_plan(legacy, detached)))
    for name, p in prior_plans.items():
        other = joint[name]
        counts['identical_122_'+name] = int(retention._same_plan(p, other)
                                           and p.orders == other.orders and p.log_orders == other.log_orders)
    for name in ('log', 'outcome'):
        p = joint[name]
        actual = original.horizons._execute(start, truth, field, p.word, 8)
        counts[name+'_hit'] = int(np.array_equal(actual, goal))
        counts[name+'_forecast'] = int(np.array_equal(actual, p.prediction))
    return counts


def _world(w, planner, model):
    n = w['seed']
    graph = worlds.design.frozen()
    src, truth, field = worlds._setting(n, w['group'])
    learned = retention._calibrate(graph, w, src, truth, field)
    routes = np.stack([flat._addresses(t)[field.ravel(), flat.SITES] for t in truth])
    if int((routes != learned).sum()) != w['wrong']:
        raise ValueError('Flat route replay disagrees')
    start = flat.patches._scenes(n, 123101, 1)[0]
    word = int(np.random.default_rng([n, 123102]).integers(1 << 32))
    scores = {str(t['depth']): _task(t, start, routes, learned, word) for t in w['tasks']}
    row = _retention(n, graph, learned, truth, field, planner, model)
    row['exact_maps'] = int(not w['wrong'] and not w['provisional'])
    return n, scores, row


def audit(record, planner, model):
    r = record['result']
    seed = 15400123 if r['pilot'] else 22300000
    groups = worlds.GROUPS*(2 if r['pilot'] else 20)
    if (record['study'] != 123 or record['module'] != 'outcomes' or type(r['pilot']) is not bool
            or r['seed'] != seed or len(r['worlds']) != len(groups)
            or flat._digest(r) != record['sha256'] or flat._digest(r['worlds']) != r['digest']):
        raise ValueError('Expected an intact study 123')
    local = worlds.certify118.audit(worlds.design.frozen())
    totals = {str(d): {} for d in DEPTHS}
    counts, changes = Counter(), []
    for i, (w, group) in enumerate(zip(r['worlds'], groups, strict=True)):
        n = seed+i
        if (w['seed'] != n or w['group'] != group or tuple(t['depth'] for t in w['tasks']) != DEPTHS):
            raise ValueError('World or horizon order changed')
    check = partial(_world, planner=planner, model=model)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n, scores, row in pool.map(check, r['worlds']):
            for d, results in scores.items():
                for name, metrics in results.items():
                    totals[d].setdefault(name, Counter()).update(metrics)
            counts.update(row)
            if (row['identical_paths'] != 2 or not row['detached_log'] or not row['identical_121']
                    or any(not row['identical_122_'+name] for name in PREVIOUS)):
                changes.append(n)
    for d, policies in totals.items():
        for name, metrics in policies.items():
            if any(r['stats'][d][name][k] != v for k, v in metrics.items() if k != 'replaced'):
                raise ValueError('Replay disagrees with reported totals')
    return dict(source=record['sha256'], pilot=r['pilot'], worlds=len(groups),
                forecasts_checked=len(groups)*len(DEPTHS)*len(ARMS), totals=totals,
                retention=dict(local=local, path_length=worlds.world.STEPS, totals=counts, changed=changes))


if __name__ == '__main__':
    import scope_outcomes as study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    source = FOLDER/('pilot.json' if args.pilot else 'summary.json')
    print(json.dumps(audit(json.loads(source.read_bytes()), study.Planner, study.load_model()),
                     sort_keys=True, separators=(',', ':')))
