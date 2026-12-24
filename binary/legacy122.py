"""Historical regression only. Replay 121's successful log decisions with 122 attached."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

import scope_retain as study


def run():
    r = json.loads(study.train122.TRAIN.read_bytes())['result']
    if study.shared_run.digest(r) != study.train122.SOURCE:
        raise ValueError('Expected the original 121 log decisions')
    prev = study.previous
    graph, model = prev.design.frozen(), study.load_model()
    totals = {subset: {str(d): Counter() for d in study.DEPTHS}
              for subset in ('all', 'unfitted_families')}
    changes = []
    for w in r['worlds']:
        seed, group = w['seed'], w['group']
        src, truth, field = prev._setting(seed, group)
        c = prev._calibrate(seed, group, graph, src, truth, field)
        maps = prev._models(graph, c, lambda b, x: prev.world.step(x, field, truth[b]))[0]
        routes = maps['safe']
        if sha256(routes.astype('<i4').tobytes()).hexdigest() != w['routes']:
            raise ValueError('Historical map changed')
        start = prev.patches._scenes(seed, 121101, 1)[0]
        planner = study.Planner(graph, routes, start, model)
        for task in w['tasks']:
            log = task['scores']['log']
            if not log['reached']:
                continue
            depth = task['depth']
            goal = study.old.horizons._execute(start, truth, field, task['requested'], depth)
            if sha256(goal).hexdigest() != task['goal']:
                raise ValueError('Historical goal changed')
            p, passes = planner.protected(goal, depth)
            actual = study.old.horizons._execute(start, truth, field, p.word, depth)
            flags = dict(solved=np.array_equal(actual, goal), single=passes == 1,
                         same_word=p.word == log['chosen'],
                         same_forecast=sha256(p.prediction).hexdigest() == log['prediction'],
                         same_orders=p.orders == [pair[0] for pair in log['ranks']])
            metrics = dict(cases=1, **{k: int(v) for k, v in flags.items()})
            totals['all'][str(depth)].update(metrics)
            if group in study.train122.HOLDOUT:
                totals['unfitted_families'][str(depth)].update(metrics)
            if not all(flags.values()):
                changes.append([seed, depth, metrics])
    return dict(source=study.train122.SOURCE, module=sha256(study.MODEL.read_bytes()).hexdigest(),
                totals=totals, changes=changes)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
