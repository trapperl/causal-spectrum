"""125. Resolve a missing command alignment before planning, or abstain."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

import layout125 as layouts
import probe125 as learner
import scope_guard as guard
import shared_run

old = guard.previous
ARMS = ('frozen', 'fixed', 'shuffle', 'designed')
POLICIES = ('log', 'learned', 'outcome', 'two')
DEPTH = 16


def _hash(x):
    return sha256(x.tobytes()).hexdigest()


def _panels(proposal, seed):
    if not proposal.panels:
        return {}
    (b, x), (_, y) = proposal.panels
    sites = np.flatnonzero(x | y)
    fixed = tuple((b, old.old.coloring._board(s)) for s in np.split(sites, [int(x.sum())]))
    for _, panel in fixed:
        panel.setflags(write=False)
    return dict(fixed=fixed, shuffle=proposal.shuffle(np.random.default_rng([seed, 125006])),
                designed=proposal.panels)


def _plan(graph, model, routes, start, goal, truth, field):
    planner = guard.Planner(graph, routes, start, model)
    choices = planner.plan(goal, DEPTH, POLICIES)
    log = choices['log']
    locked = {k: choices[k] if k in choices and guard.base.select(log, choices[k], goal)
              else log for k in POLICIES}
    records = {}
    for name, p in locked.items():
        final = guard.old.horizons._execute(start, truth, field, p.word, DEPTH)
        records[name] = dict(word=p.word, error=int((final != goal).sum()),
                             prediction=int((p.prediction != final).sum()),
                             chosen=p is not log)
    return records


def _trial(args):
    seed, group, graph, model = args
    source, truth, field = layouts.setting(seed, group)
    c = layouts.calibrate(seed, group, graph, source, truth, field)
    proposal = learner.prepare(graph, *c[:3])
    schedules = _panels(proposal, seed)
    # No future response, evaluation board or goal enters proposal construction.
    def observe(bit, x):
        return old.world.step(x, field, truth[bit])
    maps, costs, pending, inquiry, status = old._models(graph, c, observe)
    prior = maps['safe']
    open_links = np.broadcast_to(pending['safe'], prior.shape)
    methods = dict.fromkeys(ARMS, (prior, open_links, costs['safe'], {}))
    if schedules and costs['safe']:
        raise ValueError('Competing follow-ups would invalidate matched costs')
    for name, panels in schedules.items():
        answers = [observe(b, x) for b, x in panels]
        routes, unknown, details = learner.decode(proposal, panels, answers, prior, link_mask=True)
        details['evidence'] = old.old.grid._hash(*[x for _, x in panels], *answers)
        methods[name] = (routes, unknown, [int(x.sum()) for _, x in panels], details)

    correct = np.stack([old.design.indices(t, field) for t in truth])
    board = old.patches._scenes(seed, 125002, 1)[0]
    cmds = np.random.default_rng([seed, 125003]).integers(2, size=old.world.STEPS, dtype='u1')
    start = old.patches._scenes(seed, 125004, 1)[0]
    word = int(np.random.default_rng([seed, 125005]).integers(1 << DEPTH))
    goal = guard.old.horizons._execute(start, truth, field, word, DEPTH)
    paths, plans, scores = {}, {}, {}
    for name, (routes, unknown, costs, details) in methods.items():
        key = _hash(routes.astype('<i4'))
        if key not in paths:
            paths[key] = old.old.stencil.forecast(graph, routes, board, cmds)
            plans[key] = _plan(graph, model, routes, start, goal, truth, field)
        wrong = routes != correct
        scores[name] = dict(wrong=int(wrong.sum()), false=int((wrong & ~unknown).sum()),
                            pending=int(unknown.sum()), extra=costs, routes=key,
                            decode=details, plans=plans[key])
    evidence = old.world.score(field, truth, board, cmds, list(paths.values()))
    errors = dict(zip(paths, evidence['errors'], strict=True))
    for record in scores.values():
        record['errors'] = errors[record['routes']]
        record['paths'] = record['errors'].count(0)
    actions = c[3]
    return dict(seed=seed, group=group, proposal=proposal.info, frozen_status=status,
                seen=shared_run.digest([actions, inquiry]), truth=_hash(correct.astype('<i4')),
                boards=sum(a['boards'] for a in actions), grains=sum(a['grains'] for a in actions),
                start=_hash(start), goal=_hash(goal), requested=word, scores=scores,
                path_truth=evidence['truth'], path_predictions=evidence['forecast'])


def _totals(worlds):
    result = {}
    for name in ARMS:
        rows = [w['scores'][name] for w in worlds]
        result[name] = dict(worlds=len(rows), exact=sum(r['wrong'] == 0 for r in rows),
                            certified=sum(r['pending'] == 0 for r in rows),
                            boards=sum(len(r['extra']) for r in rows),
                            grains=sum(sum(r['extra']) for r in rows),
                            **{k: sum(r[k] for r in rows) for k in ('wrong', 'false', 'pending', 'paths')},
                            goals={p: sum(r['plans'][p]['error'] == 0 for r in rows) for p in POLICIES},
                            inaccurate={p: sum(r['plans'][p]['prediction'] > 0 for r in rows)
                                        for p in POLICIES})
    return result


def _summary(worlds):
    main = [w for w in worlds if w['group'] in layouts.SUPPORTED]
    controls = [w for w in worlds if w['group'] == 'unique']
    stress = [w for w in worlds if w not in main and w not in controls]
    totals = {g: _totals([w for w in worlds if w['group'] == g]) for g in layouts.GROUPS}
    totals.update(primary=_totals(main), all=_totals(worlds))
    def compare(name, measure):
        def diff(w):
            s = w['scores']
            return measure(s['designed'])-measure(s[name])
        return old.next_hidden._paired(np.array(list(map(diff, main))))
    paired = {k: dict(paths=compare(k, lambda r: r['paths']/2),
                      goals=compare(k, lambda r: int(r['plans']['log']['error'] == 0)))
              for k in ARMS[:-1]}
    def minimum(w):
        proof = w['proposal'].get('certificate')
        s = w['scores']
        return bool(proof and proof['min_boards'] == len(s['designed']['extra']) == 2 and
                    proof['min_grains'] == sum(s['designed']['extra']) and
                    all(s[k]['extra'] == s['designed']['extra'] for k in ARMS[1:]))
    accepted = totals['primary']['designed']
    decision = dict(minimum=all(map(minimum, main)),
                    maps=accepted['exact'] == accepted['certified'] == len(main),
                    paths=accepted['paths'] == 2*len(main),
                    forecasts=not any(accepted['inaccurate'].values()),
                    no_false=not any(r['false'] for r in totals['all'].values()),
                    unique=all(w['proposal']['status'] == 'unique' and not w['scores']['designed']['wrong']
                               and w['scores']['designed'] == w['scores']['frozen'] for w in controls),
                    abstain=all(w['proposal']['status'] == 'unsupported'
                                and w['scores']['designed']['pending'] > 0
                                and w['scores']['designed'] == w['scores']['frozen'] for w in stress),
                    no_extra_on_solved=all(w['scores']['frozen']['wrong'] or
                                           w['scores']['designed']['extra'] == w['scores']['frozen']['extra']
                                           for w in worlds),
                    better_paths=all(r['paths']['supported'] for r in paired.values()),
                    better_plans=all(r['goals']['supported'] for r in paired.values()))
    decision['passed'] = all(decision.values())
    return totals, paired, decision


def _sources():
    mods = (guard, guard.beam, guard.timing, guard.fit, guard.prior, guard.prior.gate,
            guard.beam.train, guard.base, guard.base.rank, guard.base.train122,
            guard.old, guard.prior.beam, guard.old.fast120, guard.old.horizons,
            old, old.flow, old.alt, old.certify118, old.next_hidden, old.old,
            old.old.previous, old.old.prior, old.old.prior.repair, old.old.measure,
            old.old.prior.parity, old.old.prior.harmonic, old.old.components, old.old.select,
            old.old.coloring, learner, learner.diagnostic, layouts)
    return {**old.old.prior.repair._sources(),
            **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in mods},
            'flow120.c': guard.old.fast120.DIGEST,
            **{k: sha256(m.MODEL.read_bytes()).hexdigest() for k, m in
               zip(('122', '123', '124'), (guard.base, guard.prior, guard), strict=True)}}


def run(seed, pilot=False):
    graph, model = old.design.frozen(), guard.load_model()
    guard.old.fast120._backend()
    jobs = [(seed+i, g, graph, model) for i, g in enumerate(layouts.GROUPS*(2 if pilot else 12))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        worlds = list(pool.map(_trial, jobs))
    totals, paired, decision = _summary(worlds)
    return dict(seed=seed, pilot=pilot, sources=_sources(), worlds=worlds,
                digest=shared_run.digest(worlds), totals=totals, paired=paired, decision=decision)


def verify(r):
    if r != run(r['seed'], r['pilot']):
        raise ValueError('Witness and planning evidence did not reproduce')
