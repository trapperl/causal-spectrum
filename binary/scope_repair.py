"""115. Spend at most one source OR target query per command. Reuse all four panels."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import scope_consistency as solver
import scope_design as design
import scope_inquiry as prior
import scope_patches as patches
import scope_questions as questions
import scope_stencil as stencil
import shared_run
import stencil_world as world


N = world.N
METHODS = ('active', 'random', 'rejected', 'solo', 'inferred', 'selective', 'base', 'supplied')
GROUPS = ('rare', 'balanced', 'blocked', 'double')
QUERY = ('active', 'random', 'rejected', 'solo')


def _check(ok):
    if not ok:
        raise ValueError('Invalid repair evidence')


def _sources():
    return {**prior._sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                  for m in (prior, solver)}}


def _setting(seed, group):
    truth = list(world.draw(seed))
    masked = ()
    if group == 'blocked':
        # The known directions select column colors with a split at row 24.
        # Horizontal multiples of three stay inside their own occupied color.
        rng = np.random.default_rng([seed, 115001])
        b = int(rng.integers(2))
        across = [d for d in world.OFFSETS if d[1] % 3]
        u = (int(rng.choice([-6, -5, -4, 4, 5, 6])), int(rng.choice([-6, -3, 0, 3, 6])))
        v = across[int(rng.integers(len(across)))]
        hidden = (0, int(rng.choice([-6, -3, 3, 6])))
        truth[b] = (u, v, hidden) if rng.integers(2) else (v, u, hidden)
        masked = (b,)
    elif group == 'double':
        masked = (0, 1)
    return truth, masked


def _source(seed, bit, x, y, observe):
    # Reproduce the active choice in 114 without spending its random control.
    passive, _, choice = questions.choose(questions.candidates(x, y), (x == 1).any(0).ravel(),
                                          np.random.default_rng([seed, 114004+bit]))
    site = choice['site']
    return prior._update(passive, questions.ask(site, observe)), site


def plan(v, source_site, seed, bit):
    """Decide all arms' locations from the common evidence before any query."""
    sites = dict(site=None, random_site=None, rejected_site=None)
    if not v.error.any():
        return sites, 'consistent'
    if source_site is not None:
        return sites, 'spent'
    sites['site'], reason = solver.localize(v)
    sites['random_site'] = int(np.random.default_rng([seed, 115010+bit]).integers(N*N))
    pool = np.flatnonzero(~v.accepted)
    sites['rejected_site'] = int(np.random.default_rng([seed, 115020+bit]).choice(
        pool if len(pool) else np.arange(N*N)))
    return sites, reason


def calibrate(seed, bit, graph, x, source_step, target_step):
    y = source_step(x)
    known, source_site = _source(seed, bit, x, y, source_step)
    panels = questions.four_boards(known)
    observed = target_step(panels)
    v = solver.inspect(graph, bit, known, panels, observed)
    sites, reason = plan(v, source_site, seed, bit)
    inferred = solver.infer_one(v) if v.error.any() else None
    a = dict(source=grid._hash(x, y), known=prior._pairs(known), source_site=source_site,
             calibration=grid._hash(panels, observed), before=int(v.error.sum()),
             reason=reason, inferred=list(inferred) if inferred is not None else None, **sites)
    updates = dict(inferred=(prior._update(known, inferred), None), base=(known, None))
    return v, updates, a


def _ask(v, updates, a, target_step):
    for name, key in (('active', 'site'), ('random', 'random_site'), ('rejected', 'rejected_site')):
        site = a[key]
        answer = questions.ask(site, target_step)
        a[key.replace('site', 'answer')] = list(answer) if answer is not None else None
        pin = (site, answer) if site is not None else None
        updates[name] = prior._update(v.known, answer), pin
    updates['solo'] = updates['active']
    return v, updates, a


def _trial(seed, side, group, graph):
    truth, masked = _setting(seed, group)
    source = prior.source_field(seed, side)
    target = patches._field(seed+50000)
    views, updates, actions = [], [], []
    for bit, offsets in enumerate(truth):
        x = patches._scenes(seed, 114002+bit, 8)
        if bit in masked:
            x[:, source == 2] = 0
        v, update, a = calibrate(seed, bit, graph, x,
                                 lambda z: world.step(z, source, offsets),
                                 lambda z: world.step(z, target, offsets))
        views.append(v)
        updates.append(update)
        actions.append(a)

    # Decide whether the selective policy needs an extra observation before
    # any target probe response is available. Reuse the original panels.
    maps, surviving = {}, {}
    guessed = [u['inferred'][0] for u in updates]
    maps['inferred'], surviving['inferred'] = solver.repair(graph, views, guessed, [None, None])
    skip = all(mask.all() and not error for _, mask, error in maps['inferred'])
    for bit, offsets in enumerate(truth):
        _ask(views[bit], updates[bit], actions[bit], lambda z: world.step(z, target, offsets))
        actions[bit]['selective_query'] = not skip and actions[bit]['site'] is not None
        updates[bit]['selective'] = updates[bit]['inferred' if skip else 'active']
    for name in QUERY:
        offsets, pins = zip(*(u[name] for u in updates), strict=True)
        maps[name], surviving[name] = solver.repair(graph, views, offsets, pins, name != 'solo')
    maps['selective'] = maps['inferred' if skip else 'active']
    maps['base'] = [(v.routes, v.accepted, int(v.error.sum())) for v in views]
    # Diagnostic alone sees unordered true sets before its four panels.
    maps['supplied'] = []
    for bit, offsets in enumerate(truth):
        full = tuple(sorted(offsets))
        x = questions.four_boards(full)
        v = solver.inspect(graph, bit, full, x, world.step(x, target, offsets))
        maps['supplied'].append((v.routes, v.accepted, int(v.error.sum())))
        updates[bit]['supplied'] = full, None

    start = patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=world.STEPS, dtype='u1')
    routes = np.array([[entry[0] for entry in maps[name]] for name in METHODS], dtype='<i4')
    paths = [stencil.forecast(graph, r, start, cmds) for r in routes]
    # True target routes enter only after every held-out prediction is locked.
    for bit, a in enumerate(actions):
        actual = design.indices(truth[bit], target)
        wrong = routes[:, bit] != actual
        old = wrong[METHODS.index('base')]
        resolved = np.stack([maps[k][bit][1] for k in METHODS])
        a.update(truth=prior._pairs(truth[bit]),
                 queried_error=None if a['site'] is None else bool(old[a['site']]),
                 fixed_links=int((old & ~wrong[0]).sum()), added_errors=int((~old & wrong[0]).sum()),
                 complete=[set(updates[bit][k][0]) == set(truth[bit]) for k in METHODS],
                 errors=wrong.sum(1).tolist(), false=(wrong & resolved).sum(1).tolist(),
                 unresolved=(~resolved).sum(1).tolist(),
                 replay=[maps[k][bit][2] for k in METHODS])
    return dict(group=group, side=side, masked=list(masked), actions=actions,
                mistakes=np.sum([a['errors'] for a in actions], axis=0).tolist(),
                alignments=surviving, inputs=grid._hash(start, cmds), maps=grid._hash(routes),
                **world.score(target, truth, start, cmds, paths))


def _stats(worlds):
    n = len(worlds)
    stats = design.summarize(worlds, METHODS)
    actions = [a for w in worlds for a in w['actions']]
    source, target, random, rejected = [np.array([a[key] is not None for a in actions])
                                        for key in ('source_site', 'site', 'random_site', 'rejected_site')]
    _check(not (source & target).any() and np.array_equal(target, random)
           and np.array_equal(target, rejected))
    complete, errors, false, unknown, replay = [np.asarray([a[k] for a in actions])
                                                for k in ('complete', 'errors', 'false',
                                                          'unresolved', 'replay')]
    before = np.array([a['before'] > 0 for a in actions])
    missing = ~complete[:, METHODS.index('base')]
    _check(np.array_equal(target, before & ~source) and (false <= errors).all()
           and (unknown+false <= N*N).all()
           and all(not a['selective_query'] or a['site'] is not None for a in actions))
    stats.update(worlds=n, source=int(source.sum()), target=int(target.sum()),
                 missed_before=int(missing.sum()), detected=int((missing & before).sum()),
                 false_alarms=int((~missing & before).sum()),
                 queried_errors=sum(a['queried_error'] is True for a in actions),
                 fixed_links=sum(a['fixed_links'] for a in actions),
                 added_errors=sum(a['added_errors'] for a in actions),
                 reasons={reason: sum(a['reason'] == reason for a in actions)
                          for reason in sorted({a['reason'] for a in actions})})
    path_errors = np.asarray([w['errors'] for w in worlds])
    values = {}
    for j, name in enumerate(METHODS):
        probes = int(target.sum()) if name in QUERY else 0
        if name == 'selective':
            probes = sum(a['selective_query'] for a in actions)
        source_count = 0 if name == 'supplied' else int(source.sum())
        s = stats['scores'][name]
        s.update(sets=int(complete[:, j].sum()), target_queries=probes,
                 transitions=24*n+source_count+probes,
                 corrected=int((missing & complete[:, j]).sum()),
                 unresolved=int(unknown[:, j].sum()), wrong_resolved=int(false[:, j].sum()),
                 ambiguous_maps=int((unknown[:, j] > 0).sum()),
                 replay_errors=int(replay[:, j].sum()), exact_maps=int((errors[:, j] == 0).sum()),
                 replay_zero_wrong=int(((replay[:, j] == 0) & (errors[:, j] > 0)).sum()))
        values[name] = dict(sets=complete[:, j].reshape(n, 2).mean(1),
                            paths=(path_errors[:, j] == 0).mean(1),
                            links=1-errors[:, j].reshape(n, 2).mean(1)/(N*N))
        if j:
            stats['paired'][name].update({k: next_hidden._paired(v-values[name][k])
                                          for k, v in values['active'].items()})
    return stats


def _decision(stats, worlds):
    rare, control = stats['rare'], stats['balanced']
    n = rare['worlds']
    s = rare['scores']['active']
    blocked = [w['actions'][w['masked'][0]] for w in worlds if w['group'] == 'blocked']
    decision = dict(
        exposure=rare['missed_before'] >= .05*2*n and rare['activity'] >= .05
                 and min(rare['crossings'], rare['collisions']) >= 50*n,
        budget=all(g['source']+g['target'] <= 2*g['worlds']
                   and len({g['scores'][k]['transitions'] for k in QUERY}) == 1 for g in stats.values()),
        detection=rare['detected'] >= .90*rare['missed_before'] and not rare['false_alarms'],
        control=control['target'] == 0 and control['scores']['active']['incorrect_links'] == 0,
        directions=s['sets'] >= .95*2*n,
        localization=rare['queried_errors'] >= .90*rare['target'],
        coverage=s['unresolved'] <= .05*rare['links'] and s['wrong_resolved'] <= .01*rare['links'],
        forecast=s['exact_paths'] >= .90*2*n and min(s[k] for k in patches.METRICS) >= .90,
        advantage=all(rare['paired'][k][m]['supported'] for k in ('base', 'random')
                      for m in ('sets', 'paths')),
        blocked=sum(a['reason'] == 'stationary' and a['complete'][0] and a['errors'][0] == 0
                    for a in blocked) >= .90*len(blocked),
        diagnostic=all(g['scores']['supplied']['exact_paths'] == 2*g['worlds']
                       and g['scores']['supplied']['incorrect_links'] == 0 for g in stats.values()))
    decision['passed'] = all(decision.values())
    return decision


def run(seed, pilot=False):
    graph = design.frozen()
    m = 2 if pilot else 24
    profiles = [(side, 'rare' if side else 'balanced') for side in prior.SIDES]*m
    profiles += [(4, 'blocked')]*m+[(1, 'double')]*m
    worlds = [_trial(seed+i, side, group, graph) for i, (side, group) in enumerate(profiles)]
    stats = {g: _stats([w for w in worlds if w['group'] == g]) for g in GROUPS}
    return dict(seed=seed, pilot=pilot, methods=list(METHODS), sources=_sources(),
                worlds=worlds, digest=shared_run.digest(worlds), stats=stats,
                decision=_decision(stats, worlds))


def verify(r):
    _check(r == run(r['seed'], r['pilot']))
