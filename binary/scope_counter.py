"""119. Challenge perfect replay and plan a long sequence under a search cap."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import certify118
import next_hidden
import scope_alternatives as alt
import scope_flow as flow
import scope_pair as old
import shared_run

design, world, patches = old.design, old.world, old.patches
GROUPS = ('paired', 'changed', 'merged', 'shuffled', 'double', 'ordinary')
METHODS = (*alt.POLICIES, 'prior')
DEPTH = 24
SEARCH = {'flow': ('safe', 8, 'flow'), 'direct': ('safe', 8, 'hamming'),
          'wide': ('safe', 110, 'hamming'), 'prior': ('prior', 8, 'flow')}


def _check(ok):
    if not ok:
        raise ValueError('Invalid counterfactual evidence')


def _setting(seed, group):
    """Change geometry and transfer conditions before any observations."""
    target = patches._field(seed+50000)
    if group in ('ordinary', 'double'):
        law = world.draw(seed)
        return law, law, target
    rng = np.random.default_rng([seed, 119001])
    def pick(seq):
        return int(rng.choice(seq))

    if group == 'shuffled':
        target = np.random.default_rng([seed, 117002]).permutation(target.ravel()).reshape(target.shape)
    values = list(range(-6, 7))
    horizontal = [x for x in values if x]
    # In the full command, one known class stays in its panel and the
    # other two cross to distinct column residues.
    sign = pick([1, -1])
    full = ((0, pick([-6, -3, 3, 6])),
            (pick(values), pick([x for x in values if (x-sign) % 3 == 0])),
            (pick(values), pick([x for x in values if (x+sign) % 3 == 0])))
    # In the other command two horizontal moves are both invisible in
    # the same row panels. Swapping them leaves calibration unchanged.
    u = pick(horizontal)
    v = pick([x for x in horizontal if x != u])
    if group == 'merged':
        v = u
    cross = (pick([x for x in values if x % 3]), pick([x for x in values if (x-u) % 3 == 0]))
    source = [full, (cross, (0, u), (0, v))]
    truth = [full, (cross, (0, v), (0, u))] if group == 'changed' else source.copy()
    if rng.integers(2):
        source.reverse()
        truth.reverse()
    return tuple(source), tuple(truth), target


def _calibrate(seed, group, graph, source_law, truth, target):
    """115 calibration with separate source and target laws. Keep source data."""
    src = old.inquiry.source_field(seed, 0 if group == 'ordinary' else 1)
    views, offsets, pins, actions, source = [], [], [], [], []
    for b, moves in enumerate(source_law):
        x = patches._scenes(seed, 114002+b, 8)
        if group != 'ordinary':
            x[:, src == 2] = 0
        y = world.step(x, src, moves)
        source.append((x, y))
        def step(z):
            return world.step(z, target, truth[b])
        def source_step(z):
            return y if z is x else world.step(z, src, moves)
        v, _, a = old.prior.repair.calibrate(seed, b, graph, x, source_step, step)
        answer = alt.questions.ask(a['site'], step)
        a['answer'] = list(answer) if answer is not None else None
        isolated = int(a['site'] is not None)+int(a['source_site'] is not None)
        a['grains'] = int((x == 1).sum()+v.x.sum())+isolated
        for key in ('random_site', 'rejected_site'):
            del a[key]
        views.append(v)
        pins.append(None if answer is None else (a['site'], answer))
        offsets.append(old.inquiry._update(v.known, answer))
        actions.append(a)
    baseline, _ = alt.solver.repair(graph, views, offsets, pins)
    return views, offsets, pins, actions, source, baseline


def _models(graph, calibration, step):
    views, offsets, pins, _, source, baseline = calibration
    previous, metadata = old._learn(views, offsets, pins, baseline,
                                    np.random.default_rng(0), step)
    routes, inquiry = alt.learn(graph, views, offsets, pins, source, step)
    prior, pending, panels = previous['joint']
    maps = {k: prior for k in METHODS}
    base_cost = [int(x.sum()) for _, x, _ in panels]
    costs = {k: base_cost for k in METHODS}
    unresolved = {k: pending for k in METHODS}
    if inquiry is not None:
        _check(not base_cost)
        maps.update(routes)
        for k, arm in inquiry['arms'].items():
            costs[k] = [len(q['sites']) for q in arm['queries']]
            unresolved[k] = np.full(world.N**2, not arm['certified'])
    return maps, costs, unresolved, inquiry, metadata['status']


def _execute(start, law, target, word):
    state = start
    for i in reversed(range(DEPTH)):
        state = world.step(state, target, law[(word >> i) & 1])
    return state


def _long(seed, graph, maps, truth, target):
    """Only the goal board crosses from the evaluator into search."""
    start = patches._scenes(seed, 119101, 1)[0]
    requested = int(np.random.default_rng([seed, 119102]).integers(1 << DEPTH))
    goal = _execute(start, truth, target, requested)
    locked = {}
    for name, (arm, width, method) in SEARCH.items():
        if name == 'prior' and np.array_equal(maps['prior'], maps['safe']):
            locked[name] = locked['flow']
        else:
            locked[name] = flow.plan(graph, maps[arm], start, goal, DEPTH, width, method)
    scores = {}
    for name, (word, prediction, work) in locked.items():
        actual = _execute(start, truth, target, word)
        error = int((actual != goal).sum())
        scores[name] = dict(chosen=word, original=word == requested, error=error,
                            reached=error == 0, prediction=old.grid._hash(prediction),
                            expected_error=int((prediction != goal).sum()),
                            model_error=int((actual != prediction).sum()), **work)
    return dict(depth=DEPTH, requested=requested, goal=old.grid._hash(goal),
                start=old.grid._hash(start), scores=scores)


def _trial(seed, group, graph):
    source_law, truth, target = _setting(seed, group)
    c = _calibrate(seed, group, graph, source_law, truth, target)
    views, _, _, actions, _, _ = c
    maps, costs, pending, inquiry, prior_status = _models(
        graph, c, lambda b, x: world.step(x, target, truth[b]))
    long = _long(seed, graph, maps, truth, target)
    short = old.challenge.run(seed, graph, {'joint': maps['safe'], 'prior': maps['prior']},
                              target, truth)
    start = patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=world.STEPS, dtype='u1')
    paths = [old.stencil.forecast(graph, maps[k], start, cmds) for k in METHODS]
    record = world.score(target, truth, start, cmds, paths)
    actual = np.stack([design.indices(t, target) for t in truth])
    scores = {}
    for i, name in enumerate(METHODS):
        route = maps[name]
        wrong = route != actual
        replay = sum(int((design.predict(graph, v.x, route[b], b) != v.y).sum())
                     for b, v in enumerate(views))
        scores[name] = dict(wrong=int(wrong.sum()), false=int((wrong & ~pending[name]).sum()),
                            certified=not pending[name].any(), panels=costs[name],
                            paths=record['errors'][i].count(0), replay=replay,
                            routes=old.grid._hash(route.astype('<i4')))
    for b, a in enumerate(actions):
        a['truth'] = old.inquiry._pairs(truth[b])
        a['source_law'] = old.inquiry._pairs(source_law[b])
    return dict(group=group, actions=actions, inquiry=inquiry, prior_status=prior_status,
                scores=scores, short=short, long=long, **record)


def _stats(rows):
    actions = [a for w in rows for a in w['actions']]
    probes = sum(int(a['site'] is not None)+int(a['source_site'] is not None) for a in actions)
    methods = {}
    for k in METHODS:
        arm = [w['scores'][k] for w in rows]
        methods[k] = dict(exact=sum(s['wrong'] == 0 for s in arm),
                          grains=sum(sum(s['panels']) for s in arm),
                          boards=sum(len(s['panels']) for s in arm),
                          **{key: sum(s[key] for s in arm)
                             for key in ('wrong', 'false', 'certified', 'paths', 'replay')})
    planning = {}
    for k in SEARCH:
        arm = [w['long']['scores'][k] for w in rows]
        planning[k] = dict(perfect=sum(s['model_error'] == 0 for s in arm),
                           **{key: sum(s[key] for s in arm)
                              for key in ('reached', 'original', 'error', 'expected_error',
                                          'model_error', 'leaves', 'transitions', 'estimates')})
    def paired(name):
        diffs = [int(w['long']['scores']['flow']['reached'])-
                 int(w['long']['scores'][name]['reached']) for w in rows]
        return next_hidden._paired(np.array(diffs))
    return dict(worlds=len(rows), calibration_grains=sum(a['grains'] for a in actions),
                calibration_boards=len(rows)*24+probes, isolated=probes,
                detected=sum(w['inquiry'] is not None for w in rows),
                scores=methods, long=planning,
                paired={k: paired(k) for k in SEARCH if k != 'flow'},
                short=old.challenge.summarize([w['short'] for w in rows]))


def _decision(rows, groups, total):
    stress = [w for w in rows if w['group'] in GROUPS[:4]]
    stable = [w for w in stress if w['group'] in ('paired', 'shuffled')]
    n = len(rows)
    safe = total['scores']['safe']
    def exposed(w):
        q = w['inquiry']
        return (q is not None and len(q['options']) > 1 and
                w['actions'][q['command']]['before'] == 0 and w['scores']['prior']['replay'] == 0)
    def within(w):
        arm = w['long']['scores']
        return (all(len(a['panels']) <= 2 for a in w['scores'].values())
                and all(a['site'] is None or a['source_site'] is None for a in w['actions'])
                and all(s['transitions']+s['estimates'] <= 4096 for s in arm.values())
                and arm['flow']['leaves'] <= 16)
    gains = np.asarray([sum(w['scores']['target']['panels'])-sum(w['scores']['safe']['panels'])
                        for w in stable])
    decision = dict(
        exposure=all(exposed(w) for w in stress),
        separation=all(w['scores'][k]['certified'] and not w['scores'][k]['wrong']
                       for w in stress for k in ('safe', 'target', 'pair')),
        transfer=next_hidden._paired(gains)['supported'],
        changed=groups['changed']['scores']['trust']['false'] > 0 and safe['false'] == 0,
        checks=all(len(w['scores']['pair']['panels']) == 1 for w in stress)
               and groups['ordinary']['scores']['safe']['boards'] == 0,
        recovery=safe['exact'] == n and safe['paths'] == 2*n and not safe['replay'],
        short=total['short']['scores']['joint']['exact_endpoints'] == n*256,
        budget=all(within(w) for w in rows),
        long=total['long']['flow']['reached'] >= n/2 and
             all(total['paired'][k]['supported'] for k in ('direct', 'wide')),
        prediction=total['long']['flow']['perfect'] == n)
    decision['passed'] = all(decision.values())
    return decision, next_hidden._paired(gains)


def run(seed, pilot=False):
    graph = design.frozen()
    groups = GROUPS*(2 if pilot else 12)
    worlds = [_trial(seed+i, g, graph) for i, g in enumerate(groups)]
    stats = {g: _stats([w for w in worlds if w['group'] == g]) for g in GROUPS}
    total = _stats(worlds)
    decision, gains = _decision(worlds, stats, total)
    deps = (alt, flow, certify118, old, old.previous, old.prior, old.prior.repair, old.measure,
            old.prior.parity, old.prior.harmonic, old.components, old.select, old.coloring, old.challenge)
    sources = {**old.prior.repair._sources(),
               **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in deps}}
    return dict(seed=seed, pilot=pilot, sources=sources, worlds=worlds, stats=stats,
                digest=shared_run.digest(worlds), total=total, decision=decision, stable_saving=gains)


def verify(r):
    _check(r == run(r['seed'], r['pilot']))
