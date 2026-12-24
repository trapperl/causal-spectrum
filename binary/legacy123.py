"""Regression on the 407 previously solved 122 goals, including three retries."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

import scope_outcomes as study


def _world(w):
    graph, prev = study.previous.design.frozen(), study.previous
    seed = w['seed']
    src, truth, field = prev._setting(seed, w['group'])
    routes = study.train123.retention122._calibrate(graph, w, src, truth, field)
    start = prev.patches._scenes(seed, 122101, 1)[0]
    planner = study.Planner(graph, routes, start, study.load_model())
    counts, retries = Counter(), []
    for t in w['tasks']:
        chosen = t['selected']['learned']
        prior = t['scores'][chosen]
        if not prior['reached']:
            continue
        d = t['depth']
        goal = study.old.horizons._execute(start, truth, field, t['requested'], d)
        if sha256(start).hexdigest() != t['start'] or sha256(goal).hexdigest() != t['goal']:
            raise ValueError('Changed historical goal')
        # Run the sequential interface. The first 404 exact forecasts end the search.
        plan, passes = planner.protected(goal, d, 'learned')
        actual = study.old.horizons._execute(start, truth, field, plan.word, d)
        if (passes != 1+int(chosen != 'log') or prior['orders'] != plan.orders
                or prior['chosen'] != plan.word or prior['log_orders'] != plan.log_orders
                or sha256(plan.prediction).hexdigest() != prior['prediction']
                or not np.array_equal(plan.prediction, actual) or not np.array_equal(goal, actual)):
            raise ValueError('Changed historical choice')
        counts[chosen] += 1
        if passes == 2:
            # Explicitly replacing the old retry changes the available skill.
            new, cost = planner.protected(goal, d)
            outcome = study.old.horizons._execute(start, truth, field, new.word, d)
            if cost != 2 or not np.array_equal(new.prediction, outcome):
                raise ValueError('Wrong forecast or cost on new retry')
            retries.append(dict(seed=seed, depth=d, prior_word=plan.word, new_word=new.word,
                                new_error=int((outcome != goal).sum())))
    return counts, retries


def run():
    r = json.loads((study.base.MODEL.parent/'summary.json').read_bytes())['result']
    digest = study.shared_run.digest(r)
    if digest != study.train123.SOURCES['122-retain']:
        raise ValueError('Expected published 122 score')
    counts, examples = Counter(), []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for hits, retries in pool.map(_world, r['worlds']):
            counts.update(hits)
            examples.extend(retries)
    if counts != {'log': 404, 'learned': 3}:
        raise ValueError('Missing historical successes')
    return dict(source=digest, model=sha256(study.MODEL.read_bytes()).hexdigest(),
                reproduced=counts, if_replaced=examples)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, separators=(',', ':')))
