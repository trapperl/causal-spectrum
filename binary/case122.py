"""Demonstrate the actual two-pass interface on 122's three extra goals.

These cases were identified after scoring. They illustrate the observed
decisions and do not estimate performance on an independent sample.
"""
from hashlib import sha256
import json

import numpy as np

import scope_retain as study


def _replay(w, task, model):
    seed, depth = w['seed'], task['depth']
    prev = study.previous
    graph = prev.design.frozen()
    src, truth, field = prev._setting(seed, w['group'])
    c = prev._calibrate(seed, w['group'], graph, src, truth, field)
    maps = prev._models(graph, c, lambda b, x: prev.world.step(x, field, truth[b]))[0]
    routes = maps['safe']
    if sha256(routes.astype('<i4').tobytes()).hexdigest() != w['routes']:
        raise ValueError('Layout changed')
    start = prev.patches._scenes(seed, 122101, 1)[0]
    target = int(np.random.default_rng([seed, 122102]).integers(1 << 32)) >> (32-depth)
    goal = study.old.horizons._execute(start, truth, field, target, depth)
    if sha256(goal).hexdigest() != task['goal']:
        raise ValueError('Goal changed')

    planner = study.Planner(graph, routes, start, model)
    plan, passes = planner.protected(goal, depth)
    actual = study.old.horizons._execute(start, truth, field, plan.word, depth)
    saved = task['scores']['learned']
    if (passes != 2 or not np.array_equal(actual, goal) or plan.word != saved['chosen']
            or plan.orders != saved['orders'] or plan.log_orders != saved['log_orders']
            or sha256(plan.prediction).hexdigest() != saved['prediction']):
        raise ValueError('Separate execution disagrees with the joint evaluation')

    rescues = []
    for step, (ours, log) in enumerate(zip(plan.orders, plan.log_orders, strict=True), 1):
        prefix = target >> (depth-step)
        parents = [0] if step == 1 else sorted(plan.kept[step-2])
        candidates = [2*x+b for x in parents for b in (0, 1)]
        if prefix not in candidates:
            break
        label = '0123456789abcdef'[candidates.index(prefix)]
        if log.index(label) >= 8 and ours.index(label) < 8:
            rescues.append(dict(step=step, log_rank=1+log.index(label),
                                learned_rank=1+ours.index(label)))
    if len(rescues) != saved['saved']:
        raise ValueError('Different local rescues')
    return dict(seed=seed, group=w['group'], depth=depth, passes=passes,
                baseline_error=task['scores']['log']['error'], error=int((actual != goal).sum()),
                chosen=f'{plan.word:0{depth}b}', rescues=rescues,
                other_solutions=[k for k, s in task['scores'].items()
                                 if k != 'learned' and s['reached']])


def run():
    record = json.loads((study.MODEL.parent/'summary.json').read_bytes())
    r = record['result']
    if (r['pilot'] or study.shared_run.digest(r) != record['sha256']
            or sha256(study.MODEL.read_bytes()).hexdigest() != r['sources']['model.json']):
        raise ValueError('Expected the scored 122 record and frozen module')
    model = study.load_model()
    gains = [_replay(w, t, model) for w in r['worlds'] for t in w['tasks']
             if not t['scores']['log']['reached']
             and t['scores'][t['selected']['learned']]['reached']]
    return dict(source=record['sha256'], extra_goals=gains)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
