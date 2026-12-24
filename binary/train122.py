"""Refit the standalone rankers from the published experiment 121 log traces."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import ranker122 as rank
import scope_disagreement as source


ROOT = Path(__file__).resolve().parents[1]/'results'
TRAIN = ROOT/'121-disagreement'/'summary.json'
SOURCE = '661a206481c827beabbb49d84fde8bc54958c42537905ad2df05ba5381eae211'
HOLDOUT = ('shuffled', 'merged')
DEPTHS = (16, 24)
EXTRA = 4


def _collect(planner, task, goal):
    """Follow 121 log decisions. Attach labels only after the features are fixed."""
    depth = task['depth']
    words, states = np.zeros(1, dtype=np.int64), planner.start[None]
    hist = np.zeros((1, len(rank.HISTORY)))
    rows = []
    for t in range(1, depth+1):
        left = depth-t
        order = np.argsort(words)
        words = (2*words[order, None]+np.arange(2)).ravel()
        children = np.stack([source.previous.flow._advance(
            planner.tables[b], states[order], planner.routes[b], b) for b in (0, 1)],
            axis=1).reshape((-1, *goal.shape))
        if left:
            values = rank.measures(planner.flow.project(children, left), children, goal, left)
            x, new = rank.features(values, hist[order].repeat(2, axis=0))
            losses = values[:, :2].T
        else:
            losses = [(children != goal).sum((1, 2))]*2
        orders = [np.argsort(v, kind='stable') for v in losses]
        if 'scores' in task:
            for a, code in zip(orders, task['scores']['log']['ranks'][t-1], strict=True):
                if a.tolist() != [int(c, 16) for c in code]:
                    raise ValueError('Training order differs from 121')
        if left and t >= 4:
            # Keep every negative even if an earlier decision removed the solution.
            rows.append((x, left, words.copy(), orders[0][:8]))
        take = orders[0][:8]
        words, states = words[take], children[take]
        if left:
            hist = new[take]
    if 'scores' in task and int(words[0]) != task['scores']['log']['chosen']:
        raise ValueError('Training replay lost the selected word')
    return [(x, np.full(len(x), left), w == (task['requested'] >> left),
             np.isin(np.arange(len(w)), keep)) for x, left, w, keep in rows]


def _world(w):
    seed, group = w['seed'], w['group']
    prev = source.previous
    graph = prev.design.frozen()
    src, truth, field = prev._setting(seed, group)
    c = prev._calibrate(seed, group, graph, src, truth, field)
    routes = prev._models(graph, c, lambda b, x: prev.world.step(x, field, truth[b]))[0]['safe']
    if sha256(routes.astype('<i4').tobytes()).hexdigest() != w['routes']:
        raise ValueError('Training map differs from 121')
    start = prev.patches._scenes(seed, 121101, 1)[0]
    planner = source.Planner(graph, routes, start)
    rows = []
    for task in w['tasks']:
        if task['depth'] in DEPTHS:
            goal = source.horizons._execute(start, truth, field, task['requested'], task['depth'])
            if sha256(goal).hexdigest() != task['goal'] or sha256(start).hexdigest() != task['start']:
                raise ValueError('Training task differs from 121')
            rows.extend(_collect(planner, task, goal))
    # Extra starts and goals use the same 80 training worlds and learned routes.
    starts = prev.patches._scenes(seed, 122301, EXTRA)
    words = np.random.default_rng([seed, 122302]).integers(1 << 24, size=EXTRA)
    for board, word in zip(starts, words, strict=True):
        goal = source.horizons._execute(board, truth, field, int(word), 24)
        task = dict(depth=24, requested=int(word))
        rows.extend(_collect(source.Planner(graph, routes, board), task, goal))
    return rows


def examples():
    r = json.loads(TRAIN.read_bytes())['result']
    if r['pilot'] or source.shared_run.digest(r) != SOURCE:
        raise ValueError('Expected the published 121 record')
    worlds = [w for w in r['worlds'] if w['group'] not in HOLDOUT]
    if len(worlds) != 80:
        raise ValueError('Wrong training split')
    rows = [row for w in worlds for row in _world(w)]
    return tuple(np.concatenate(v) for v in zip(*rows, strict=True))


def train(data):
    x, remaining, y, keep = data
    evidence = sha256()
    for a in data:
        evidence.update(a.tobytes())
    # The first time a retained set no longer includes the label, weight the
    # full decision eightfold. The kept-only fit sees the same frame weights.
    alive = (y & keep).reshape(-1, 16).any(1)
    start = np.r_[True, np.diff(remaining[::16]) > 0]
    first_loss = ~alive & (start | np.r_[False, alive[:-1]])
    if first_loss.sum() != y[~keep].sum():
        raise ValueError('Training labels and first drops disagree')
    weights = np.repeat(np.where(first_loss, 8., 1.), 16)
    return dict(source=SOURCE, first_loss_weight=8, examples=evidence.hexdigest(), worlds=80, depths=list(DEPTHS), extra=EXTRA,
                excluded=list(HOLDOUT), columns=list(rank.NAMES),
                discarded=int((~keep).sum()), discarded_positive=int(y[~keep].sum()),
                no_match=int((y.reshape(-1, 16).sum(1) == 0).sum()),
                arms=dict(learned=rank.fit(x, remaining, y, weights=weights),
                          local=rank.fit(x, remaining, y, temporal=False, weights=weights),
                          kept=rank.fit(x[keep], remaining[keep], y[keep], weights=weights[keep])))


if __name__ == '__main__':
    print(json.dumps(train(examples()), sort_keys=True, separators=(',', ':'), allow_nan=False))
