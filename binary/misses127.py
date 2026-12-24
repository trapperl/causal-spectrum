"""Post-score only. Trace every log miss using the same inferred map."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import observe127
from plot127 import SOURCE
import scope_anchor as study


prior = study.prior
depth = prior.DEPTH


def search(planner, goal, width):
    words = np.array([0], dtype=np.int64)
    boards = planner.start[None]
    ranks, cost = [], 0
    for left in reversed(range(depth)):
        children, x, _, _, order = prior.guard.beam.expand(planner, goal, words, boards, left)
        ranks.append(children[order].tolist())
        keep = order[:width]
        words, boards = children[keep], x[keep]
        cost += len(children)*(1+left)
    return int(words[0]), boards[0], ranks, cost


def explain(args):
    w, name, graph = args
    seed = w['seed']
    source, laws, field = study.setting(seed, w['group'])
    law = laws[study.TWINS.index(name)]
    calibration = prior.layouts.calibrate(seed, 'blind', graph, source, law, field)
    step = lambda b, x: prior.old.world.step(x, field, law[b])
    maps, _, pending, _, _ = prior.old._models(graph, calibration, step)
    inquiry = observe127.prepare(graph, *calibration[:3])
    routes, unknown, _ = inquiry.resolve(maps['safe'], pending['safe'], step)
    start = prior.old.patches._scenes(seed, 127005, 1)[0]
    execute = lambda word: prior.guard.old.horizons._execute(start, law, field, word, depth)
    goal = execute(w['requested'])
    twin = w['twins'][name]
    arm = twin['scores']['designed']
    if (unknown.any() or prior._hash(routes.astype('<i4')) != arm['routes']
            or prior._hash(goal) != twin['goal']):
        raise ValueError('Different goal or inferred map')
    planner = prior.guard.Planner(graph, routes, start, prior.guard.load_model())
    output = {}
    for width in (8, 16):
        word, forecast, ranks, cost = search(planner, goal, width)
        error = int((forecast != goal).sum())
        if not np.array_equal(execute(word), forecast):
            raise ValueError('Endpoint discrepancy')
        if width == 8 and (arm['plans']['log']['word'] != word or arm['plans']['log']['error'] != error):
            raise ValueError('Changed scored search')
        # Only now compare the frozen ranking against the generating word.
        lost = None
        for t, ranking in enumerate(ranks, 1):
            prefix = w['requested'] >> (depth-t)
            position = ranking.index(prefix)+1
            if position > width:
                lost = dict(step=t, rank=position, candidates=len(ranking))
                break
        output[str(width)] = dict(word=word, error=error, updates=cost, lost=lost)
    return dict(seed=seed, group=w['group'], pairing=name, requested=w['requested'],
                prior_errors={k: v['error'] for k, v in arm['plans'].items()}, widths=output)


def run():
    path = Path(__file__).resolve().parents[1]/'results/127-anchor/summary.json'
    data = json.loads(path.read_bytes())['result']
    if study.shared_run.digest(data) != SOURCE:
        raise ValueError('Expected scored 127 record')
    graph = prior.old.design.frozen()
    prior.guard.old.fast120._backend()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(explain, [(w, k, graph) for w in data['worlds'] for k in study.TWINS]))
    def summary(subset):
        return dict(worlds=len(subset),
                    solved={width: sum(not r['widths'][width]['error'] for r in subset)
                            for width in ('8', '16')},
                    gained=sum(bool(r['widths']['8']['error']) and not r['widths']['16']['error'] for r in subset),
                    lost=sum(bool(r['widths']['16']['error']) and not r['widths']['8']['error'] for r in subset))
    return dict(source=SOURCE, exploratory=True,
                primary=summary([r for r in rows if r['group'] == 'blind']), all=summary(rows),
                digest=study.shared_run.digest(rows),
                misses=[r for r in rows if any(v['error'] for v in r['widths'].values())])


if __name__ == '__main__':
    print(study.shared_run.encode(run()).decode())
