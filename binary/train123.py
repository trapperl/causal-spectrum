"""Replay paired completions on previously published log misses, never on fresh worlds."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

import fork123 as gate
import retention122
import scope_retain as old

ROOT = old.train122.ROOT
SOURCES = {'121-disagreement': old.train122.SOURCE,
           '122-retain': '360bfc029b244dd531dfe2bdbe67b0a23cb5ed6a0cf8dbeb4e4bb9dafa73fc60'}
HOLDOUT = old.train122.HOLDOUT
prev = old.previous


def _expand(planner, parents, boards):
    order = np.argsort(parents)
    words = (parents[order, None]*2+np.arange(2)).ravel()
    children = np.stack([prev.flow._advance(planner.tables[b], boards[order],
                                             planner.routes[b], b) for b in (0, 1)], axis=1)
    return words, children.reshape((-1, *planner.start.shape)), order.repeat(2)


def _finish(planner, goal, parents, boards, left):
    """Both suffixes apply log only. Final step always ranks by Hamming error."""
    for remaining in reversed(range(left)):
        words, children, _ = _expand(planner, parents, boards)
        if remaining:
            guess = planner.flow.project(children, remaining)
            q = np.where(goal == 1, guess, 1.-guess)
            loss = -np.log(np.clip(q, 1e-6, 1.)).sum((1, 2))
        else:
            loss = (children != goal).sum((1, 2))
        keep = np.argsort(loss, kind='stable')[:8]
        parents, boards = words[keep], children[keep]
    return int(parents[0]), boards[0]


def _pairs(planner, goal, depth):
    """Cache the unchanged suffix by running the original search once."""
    parents, boards = np.array([0], dtype=np.int64), planner.start[None]
    forks, orders = [], []
    for step in range(1, depth+1):
        left = depth-step
        words, children, ranks = _expand(planner, parents, boards)
        if left:
            v = old.rank.measures(planner.flow.project(children, left), children, goal, left)
            loss = v[:, 0]
        else:
            loss = (children != goal).sum((1, 2))
        log = np.argsort(loss, kind='stable')
        orders.append(old._encode(log))
        if gate.disputed(step, left):
            take = gate.bonus(log)[:8]
            x = gate.features(step, left, v, ranks)
            word, board = _finish(planner, goal, words[take], children[take], left)
            forks.append((step, x, word, board))
        parents, boards = words[log[:8]], children[log[:8]]
    return int(parents[0]), boards[0], orders, forks


def _world(item):
    number, w = item
    seed = w['seed']
    graph = prev.design.frozen()
    src, truth, field = prev._setting(seed, w['group'])
    routes = retention122._calibrate(graph, w, src, truth, field)
    start = prev.patches._scenes(seed, number*1000+101, 1)[0]
    planner = old.Planner(graph, routes, start, None)
    data = []
    for t in w['tasks'][-2:]:
        log = t['scores']['log']
        if not log['expected_error']:
            continue
        d = t['depth']
        goal = old.old.horizons._execute(start, truth, field, t['requested'], d)
        if (d not in (24, 32) or sha256(goal).hexdigest() != t['goal']
                or sha256(start).hexdigest() != t['start']):
            raise ValueError('Training example changed')
        word, board, orders, forks = _pairs(planner, goal, d)
        saved = log['orders'] if number == 122 else [pair[0] for pair in log['ranks']]
        if word != log['chosen'] or saved != orders or sha256(board).hexdigest() != log['prediction']:
            raise ValueError('Original log policy changed')
        # The simulator sees locked choices only. Distinct words can solve the same task.
        def evaluate(choice, forecast):
            actual = old.old.horizons._execute(start, truth, field, choice, d)
            if not np.array_equal(actual, forecast):
                raise ValueError('Training forecast error')
            return int((goal != actual).sum())
        error = evaluate(word, board)
        if error != log['error']:
            raise ValueError('Original outcome changed')
        for step, x, alternative, prediction in forks:
            changed = evaluate(alternative, prediction)
            data.append([seed, d, step, error, changed, alternative, list(x)])
    return data


def examples():
    jobs = []
    for folder, digest in SOURCES.items():
        r = json.loads((ROOT/folder/'summary.json').read_bytes())['result']
        if old.shared_run.digest(r) != digest:
            raise ValueError('Changed source record')
        jobs.extend((int(folder[:3]), w) for w in r['worlds']
                    if w['group'] not in HOLDOUT
                    and any(t['scores']['log']['expected_error'] for t in w['tasks'][-2:]))
    with ProcessPoolExecutor(max_workers=5) as pool:
        return [row for rows in pool.map(_world, jobs) for row in rows]


def train(rows):
    pairs = [(x, gate.reward(e, f)) for _, _, _, e, f, _, x in rows]
    weights = gate.fit(pairs)
    cutoffs = {str(d): gate.schedule(rows, weights, d) for d in old.DEPTHS}
    totals = [sum(gate.reward(e, f) for _, _, step, e, f, _, _ in rows if step == t)
              for t in range(4, 20)]
    return dict(cutoffs=cutoffs, best_step=4+totals.index(max(totals)), sources=SOURCES, excluded=list(HOLDOUT), depths=[24, 32],
                worlds=len({r[0] for r in rows}), goals=len({tuple(r[:2]) for r in rows}),
                pairs=len(rows), digest=old.shared_run.digest(rows),
                improved=sum(y > 0 for x, y in pairs), worsened=sum(y < 0 for x, y in pairs),
                exact=sum(r[4] == 0 for r in rows),
                rescued_goals=len({tuple(r[:2]) for r in rows if r[4] == 0}),
                columns=list(gate.NAMES), ridge=gate.RIDGE, scale=gate.SCALE, weights=weights)


if __name__ == '__main__':
    print(json.dumps(train(examples()), sort_keys=True, separators=(',', ':')))
