"""127. Can two experimental boards create their own alignment witness?"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import bridge127 as bridge
import schedule127 as schedule
import scope_witness as prior
import shared_run


old = prior.old
GROUPS = ('blind', 'blind', 'blind', 'blind', 'saturated', 'obstructed')
ARMS = ('frozen', 'shuffle', 'three', 'designed')
TWINS = ('same', 'reversed')


def setting(seed, group):
    """Construct related worlds before inspecting any inferred masks or schedules."""
    source, _, field = prior.layouts.setting(seed, 'blind')
    rng = np.random.default_rng([seed, 127001])
    if group == 'saturated':
        field = rng.integers(2, size=field.shape, dtype='u1')
        field[rng.choice(48, 16, replace=False)] = 2
    elif group == 'obstructed':
        field[rng.integers(48)] = rng.integers(2, size=48)
        source = (((0, -6), (0, -5), source[0][2]), ((0, -4), (0, 4), source[1][2]))
    elif group != 'blind':
        raise ValueError('Unknown 127 family')
    a, b, visible = source[1]
    return source, (source, (source[0], (b, a, visible))), field


def _prepare(seed, group, graph):
    source, laws, field = setting(seed, group)
    c, twin = [prior.layouts.calibrate(seed, 'blind', graph, source, law, field) for law in laws]
    if (c[1:4] != twin[1:4] or any(not np.array_equal(v.x, w.x) or not np.array_equal(v.y, w.y)
                                   for v, w in zip(c[0], twin[0], strict=True))):
        raise ValueError('The twins have different observation histories')
    # No law, source field, seed, group or goal enters the design.
    q = bridge.inspect(graph, *c[:3])
    schedules, proof = {}, None
    if q is not None:
        planned, proof = schedule.design(q)
        schedules = dict(designed=planned, three=schedule.fallback(q),
                         shuffle=schedule.shuffle(planned, np.random.default_rng([seed, 127002])))
    return c, laws, field, q, proof, schedules


def _plans(schedules):
    return {k: [dict(bit=b, grains=int(x.sum()), panel=prior._hash(x)) for b, x in p]
            for k, p in schedules.items()}


def _observe(graph, c, q, schedules, law, field):
    def step(bit, x):
        return old.world.step(x, field, law[bit])
    maps, costs, pending, inquiry, _ = old._models(graph, c, step)
    previous = prior.learner.prepare(graph, *c[:3])
    if previous.panels or costs['safe'] or inquiry:
        raise ValueError('Expected a 125 blind control')
    baseline = maps['safe']
    open_links = np.broadcast_to(pending['safe'], baseline.shape)
    methods = dict.fromkeys(ARMS, (baseline, open_links, {}))
    for name, panels in schedules.items():
        replies = [step(b, x) for b, x in panels]
        routes, unknown, info = bridge.decode(q, panels, replies, baseline)
        info['replies'] = prior._hash(np.stack(replies))
        methods[name] = routes, unknown, info
    return methods


def _task(graph, model, law, field, methods, scenes):
    board, cmds, start, word = scenes
    goal = prior.guard.old.horizons._execute(start, law, field, word, prior.DEPTH)
    correct = np.stack([old.design.indices(t, field) for t in law])
    paths, plans, scores = {}, {}, {}
    for k in ARMS:
        routes, unknown, info = methods[k]
        digest = prior._hash(routes.astype('<i4'))
        if digest not in paths:
            paths[digest] = old.old.stencil.forecast(graph, routes, board, cmds)
            plans[digest] = prior._plan(graph, model, routes, start, goal, law, field)
        wrong = routes != correct
        scores[k] = dict(routes=digest, wrong=int(wrong.sum()), false=int((wrong & ~unknown).sum()),
                         pending=int(unknown.sum()), decode=info, plans=plans[digest])
    result = old.world.score(field, law, board, cmds, list(paths.values()))
    errors = dict(zip(paths, result['errors'], strict=True))
    for score in scores.values():
        score['errors'] = errors[score['routes']]
        score['paths'] = score['errors'].count(0)
    return dict(goal=prior._hash(goal), truth=prior._hash(correct.astype('<i4')),
                path_truth=result['truth'], path_predictions=result['forecast'], scores=scores)


def _trial(args):
    seed, group, graph, model = args
    c, laws, field, q, proof, schedules = _prepare(seed, group, graph)
    probes = _plans(schedules)
    methods = [_observe(graph, c, q, schedules, law, field) for law in laws]
    if probes != _plans(schedules):
        raise ValueError('Probes changed after observing a reply')
    board = old.patches._scenes(seed, 127003, 1)[0]
    cmds = np.random.default_rng([seed, 127004]).integers(2, size=32, dtype='u1')
    start = old.patches._scenes(seed, 127005, 1)[0]
    word = int(np.random.default_rng([seed, 127006]).integers(1 << prior.DEPTH))
    twins = {k: _task(graph, model, law, field, arm, (board, cmds, start, word))
             for k, law, arm in zip(TWINS, laws, methods, strict=True)}
    return dict(seed=seed, group=group, calibration=shared_run.digest(c[3]),
                boards=sum(a['boards'] for a in c[3]), grains=sum(a['grains'] for a in c[3]),
                info=q.info if q else None, proof=proof, probes=probes, start=prior._hash(start),
                requested=word, twins=twins)


def _stats(rows):
    results = {}
    for arm in ARMS:
        scores = [t['scores'][arm] for w in rows for t in w['twins'].values()]
        results[arm] = dict(exact=sum(r['wrong'] == 0 for r in scores),
                            certified=sum(r['pending'] == 0 for r in scores),
                            **{k: sum(r[k] for r in scores) for k in ('wrong', 'false', 'pending', 'paths')},
                            goals={k: sum(r['plans'][k]['error'] == 0 for r in scores) for k in prior.POLICIES},
                            inaccurate={k: sum(r['plans'][k]['prediction'] > 0 for r in scores)
                                        for k in prior.POLICIES},
                            boards=2*sum(len(w['probes'].get(arm, [])) for w in rows),
                            grains=2*sum(p['grains'] for w in rows for p in w['probes'].get(arm, [])))
    return dict(layouts=len(rows), worlds=len(rows)*2, scores=results,
                two=sum(len(w['probes'].get('designed', [])) == 2 for w in rows),
                reasons=dict(Counter(w['proof']['reason'] if w['proof'] else 'unrecognized' for w in rows)))


def _paired(rows, arm, metric):
    values = []
    def value(r):
        return r['paths']/2 if metric == 'paths' else float(r['plans']['log']['error'] == 0)
    for row in rows:
        differences = [value(t['scores']['designed'])-value(t['scores'][arm])
                       for t in row['twins'].values()]
        values.append(sum(differences)/len(differences))
    return old.next_hidden._paired(np.array(values))


def _certified(w):
    if not w['proof']:
        return False
    a, b = [w['twins'][k]['scores']['designed']['decode'] for k in TWINS]
    plan = w['probes']['designed']
    sizes = lambda ps: [(p['bit'], p['grains']) for p in ps]
    return (w['info']['min_grains'] == w['info']['free']+1 == w['info']['log2_maps']
            and all(sum(p['grains'] for p in ps) == w['info']['min_grains']
                    for ps in w['probes'].values())
            and sizes(plan) == sizes(w['probes']['shuffle'])
            and [p['grains'] for p in plan] == w['proof']['ranks']
            and w['proof']['min_boards'] == len(plan)
            and a['anchor'] == b['anchor'] == w['proof']['anchor']
            and not (a['remaining'] or b['remaining'])
            and a['orders'] != b['orders'] and a['replies'] != b['replies'])


def _summary(worlds):
    stats = {g: _stats([w for w in worlds if w['group'] == g]) for g in dict.fromkeys(GROUPS)}
    stats['all'] = _stats(worlds)
    main = [w for w in worlds if w['group'] == 'blind']
    paired = {a: {k: _paired(main, a, k) for k in ('paths', 'goals')} for a in ARMS[:-1]}
    two = np.array([float(len(w['probes'].get('designed', [])) == 2) for w in main])
    majority = old.next_hidden._paired(two-.5)
    totals = stats['all']
    scores = totals['scores']
    chosen = scores['designed']
    decision = dict(guarantees=all(_certified(w) for w in worlds),
                    exact=chosen['exact'] == chosen['certified'] == totals['worlds'],
                    paths=chosen['paths'] == 2*totals['worlds'],
                    forecasts=not any(chosen['inaccurate'].values()),
                    no_false=not any(a['false'] for a in scores.values()),
                    reference=scores['three']['exact'] == totals['worlds']
                              and scores['three']['goals'] == chosen['goals'],
                    two_board_majority=majority['supported'],
                    stress=all(stats[k]['reasons'] == {reason: stats[k]['layouts']}
                               for k, reason in (('saturated', 'no room for anchor'),
                                                 ('obstructed', 'no partition'))),
                    gains=all(paired[k][metric]['supported'] for k in ('frozen', 'shuffle')
                              for metric in ('goals', 'paths')))
    decision['passed'] = all(decision.values())
    return dict(totals=stats, paired=paired, excess_over_half=majority, decision=decision)


def run(seed, pilot=False):
    graph, model = old.design.frozen(), prior.guard.load_model()
    prior.guard.old.fast120._backend()
    jobs = [(seed+i, g, graph, model) for i, g in enumerate(GROUPS*(1 if pilot else 8))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        worlds = list(pool.map(_trial, jobs))
    sources = {**prior._sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                     for m in (prior, bridge, schedule)}}
    return dict(seed=seed, pilot=pilot, worlds=worlds, digest=shared_run.digest(worlds),
                sources=sources, **_summary(worlds))


def verify(record):
    if run(record['seed'], record['pilot']) != record:
        raise ValueError('Mismatch in 127 anchor evidence')
