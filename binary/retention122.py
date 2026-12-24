"""122. Check 110's graph, 119's observations and paths, and 121's log planner.

Run the old planner alone and the new planner with both policies active on a
separate eight-step goal. Predict both 119 trajectories on either side of
that call. Neither trajectory contributes evidence to either plan.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import scope_disagreement as old


previous = old.previous
FOLDER = Path(__file__).resolve().parents[1]/'results/122-retain'


def _calibrate(graph, w, src, truth, field):
    """Reproduce the saved observations with the pre-122 inference procedure."""
    c = previous._calibrate(w['seed'], w['group'], graph, src, truth, field)
    maps, _, pending, inquiry, _ = previous._models(
        graph, c, lambda b, x: previous.world.step(x, field, truth[b]))
    routes = maps['safe']
    actual = np.stack([previous.design.indices(cmd, field) for cmd in truth])
    if (previous.shared_run.digest([c[3], inquiry]) != w['measurements']
            or sha256(routes.astype('<i4').tobytes()).hexdigest() != w['routes']
            or int((actual != routes).sum()) != w['wrong']
            or int(pending['safe'].sum()) != w['provisional']):
        raise ValueError('Calibration, routes or certification changed')
    return routes


def _same_plan(before, after):
    return (before.word == after.word and before.work == after.work
            and before.kept == after.kept and np.array_equal(before.prediction, after.prediction))


def _check_world(w, graph, planner, model):
    seed = w['seed']
    src, truth, field = previous._setting(seed, w['group'])
    routes = _calibrate(graph, w, src, truth, field)

    # Reuse 119's two complementary paths at the original length.
    board = previous.patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(
        2, size=previous.world.STEPS, dtype='u1')
    before = previous.old.stencil.forecast(graph, routes, board, cmds)

    start = previous.patches._scenes(seed, 122201, 1)[0]
    word = int(np.random.default_rng([seed, 122202]).integers(256))
    goal = old.horizons._execute(start, truth, field, word, 8)
    nodes = graph[1].copy()
    inputs = (start.copy(), goal.copy(), routes.copy())
    reference = old.Planner(graph, routes, start).plan(goal, 8, ['log'])['log']
    joint = planner(graph, routes, start, model).plan(goal, 8, ['log', 'learned'])
    if (not np.array_equal(nodes, graph[1]) or graph[1].flags.writeable or
            any(not np.array_equal(a, b) for a, b in zip(inputs, (start, goal, routes), strict=True))):
        raise ValueError('Search modified graph, routes, initial state or goal')
    after = previous.old.stencil.forecast(graph, routes, board, cmds)

    scores = previous.world.score(field, truth, board, cmds, [before, after])
    left, right = scores['errors']
    row = dict(worlds=1, exact_maps=int(not w['wrong'] and not w['provisional']),
               identical_paths=int(np.all(before == after, axis=(0, 2, 3)).sum()),
               exact_before=left.count(0), exact_after=right.count(0),
               lost_paths=sum(x == 0 and y != 0 for x, y in zip(left, right, strict=True)),
               identical_log=int(_same_plan(reference, joint['log'])))
    for name, plan in [('old', reference), ('log', joint['log']), ('learned', joint['learned'])]:
        actual = old.horizons._execute(start, truth, field, plan.word, 8)
        row[name+'_hit'] = int(np.array_equal(actual, goal))
        row[name+'_forecast'] = int(np.array_equal(plan.prediction, actual))
    return row


def audit(record, planner, model):
    r = record['result']
    groups = previous.GROUPS*(2 if r['pilot'] else 20)
    seed = 15400122 if r['pilot'] else 22200000
    if (record['study'] != 122 or r['seed'] != seed or len(r['worlds']) != len(groups)
            or previous.shared_run.digest(r) != record['sha256']):
        raise ValueError('Expected an intact study 122')
    graph = previous.design.frozen()
    local = previous.certify118.audit(graph)
    counts = Counter()
    failures = []
    for i, (w, group) in enumerate(zip(r['worlds'], groups, strict=True)):
        if w['seed'] != seed+i or w['group'] != group:
            raise ValueError('World order changed')
        row = _check_world(w, graph, planner, model)
        counts.update(row)
        if (not row['identical_log'] or row['identical_paths'] != 2 or row['lost_paths']
                or row['old_hit'] != row['log_hit']):
            failures.append(w['seed'])
    if previous.certify118.audit(graph) != local:
        raise ValueError('Local graph audit changed')
    return dict(source=record['sha256'], pilot=r['pilot'], local=local,
                path_length=previous.world.STEPS, totals=counts, changed=failures)


if __name__ == '__main__':
    import scope_retain

    print(json.dumps([audit(json.loads((FOLDER/name).read_bytes()),
                            scope_retain.Planner, scope_retain.load_model())
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
