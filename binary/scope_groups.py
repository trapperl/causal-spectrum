"""117. Choose a second board in the coordinates left free by 116."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import scope_components as components
import scope_design as design
import scope_inquiry as inquiry
import scope_measure as measure
import scope_observe as prior
import scope_patches as patches
import scope_represent as select
import scope_stencil as stencil
import shared_run
import stencil_world as world


N = world.N
GROUPS = ('coupled', 'shuffled', 'double', 'separated', 'ordinary')
METHODS = ('planned', 'prior', 'margin', 'random', 'roots', 'repeat', 'all')


def _check(ok):
    if not ok:
        raise ValueError('Invalid grouped observation evidence')


def _advance(belief, bit, x, y):
    return replace(belief, rows=belief.rows+measure._rows(belief.targets[bit], x, y))


def _record(bit, x, y, gain, guarantee):
    return dict(bit=bit, x=prior._packed(x), xy=grid._hash(x, y), grains=int(x.sum()),
                gain=gain, guarantee=guarantee)


def _groups(belief, result):
    _, pending, _, rank = result
    sites = np.flatnonzero(belief.labels[:, 0] != belief.labels[:, 1])
    parts = components.partition(belief.rows, sites)
    _check(len(parts)+rank == len(sites)
           and sorted(i for c in parts for i in c) == np.flatnonzero(pending).tolist())
    return parts


def _supported(model, sites):
    if model.info['binary'] != model.info['independent']:
        return False
    return all(np.bincount(opt[sites].ravel()).max(initial=0) <= 2 for opt in model.targets)


def _learn(views, offsets, pins, baseline, rng, observe):
    """Reuse 116's first measurement. Derive groups without labels or seed."""
    model, status = measure.deduce(views, offsets, pins, baseline)
    first = None
    history = []
    binary = 0
    if model is None:
        base = np.stack([r for r, _, _ in baseline]), np.ones(N*N, bool)
    else:
        base = model.update()
        binary = model.info['binary']
        sites = np.flatnonzero(base[1])
        supported = _supported(model, sites)
        if len(sites):
            plan = measure._best(model, sites, base[2], True)
            b, x = plan.bit, plan.x
            y = observe(b, x)
            history.append((b, x, y))
            first = _record(b, x, y, plan.gain, plan.guaranteed)
            model = _advance(model, b, x, y)
            base = model.update()
        if not supported:
            status = 'outside binary family'
    maps = {k: base[:2] for k in METHODS}
    parts = dict.fromkeys(METHODS, ())
    probes = dict.fromkeys(METHODS)
    evidence = {k: history.copy() for k in METHODS}
    search = {}
    if status == 'ready':
        groups = _groups(model, base)
        parts = dict.fromkeys(METHODS, groups)
        # Finish every arm's selection before calling the observation generator.
        plans, search = select.plan(groups, model.targets, base[2],
                                    first['bit'] if first else None, rng)
        observed = {}
        for name, board in plans.items():
            bit = board.bit
            key = bit, board.origins
            if key not in observed:
                x = np.zeros((N, N), 'u1')
                x.flat[list(board.origins)] = 1
                y = observe(bit, x)
                updated = _advance(model, bit, x, y)
                result = updated.update()
                new_groups = _groups(updated, result)
                observed[key] = x, y, result, new_groups
            x, y, result, remaining = observed[key]
            _check(len(groups)-len(remaining) >= board.gain
                   and base[1].sum()-result[1].sum() >= board.guarantee)
            probes[name] = _record(bit, x, y, board.gain, board.guarantee)
            evidence[name].append((bit, x, y))
            maps[name] = result[:2]
            parts[name] = remaining
    info = dict(status=status, binary=binary, first=first, probes=probes, search=search,
                components={k: shared_run.digest(c) for k, c in parts.items()},
                bits={k: len(c) if status == 'ready' else None for k, c in parts.items()},
                multiple=sum(len(c) > 1 for c in parts['prior']),
                largest=max(map(len, parts['prior']), default=0),
                open={k: prior._packed(maps[k][1]) for k in METHODS})
    return maps, evidence, info


def _trial(seed, group, graph):
    truth, target = prior._setting(seed, 'coupled' if group == 'shuffled' else group)
    if group == 'shuffled':
        target = np.random.default_rng([seed, 117002]).permutation(target.ravel()).reshape(N, N)
    views, offsets, pins, actions, baseline = prior._calibrate(seed, group, graph, truth, target)
    maps, evidence, info = _learn(views, offsets, pins, baseline,
                                  np.random.default_rng([seed, 117003]),
                                  lambda b, x: world.step(x, target, truth[b]))
    routes = np.array([maps[k][0] for k in METHODS], dtype='<i4')
    start = patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=world.STEPS, dtype='u1')
    paths = [stencil.forecast(graph, r, start, cmds) for r in routes]
    score = world.score(target, truth, start, cmds, paths)
    # Scoring labels enter only after all the predicted trajectories are locked.
    actual = np.array([design.indices(t, target) for t in truth])
    wrong = routes != actual
    pending = np.stack([maps[k][1] for k in METHODS])
    replay = []
    for j, name in enumerate(METHODS):
        panels = [(b, v.x, v.y) for b, v in enumerate(views)]+evidence[name]
        replay.append(int(sum((design.predict(graph, x, routes[j, b], b) != y).sum()
                              for b, x, y in panels)))
    for t, a in zip(truth, actions, strict=True):
        a['truth'] = inquiry._pairs(t)
    return dict(group=group, actions=actions, inputs=grid._hash(start, cmds), maps=grid._hash(routes),
                mistakes=wrong.sum((1, 2)).tolist(), sites=pending.sum(1).tolist(),
                false=(wrong & ~pending[:, None]).sum((1, 2)).tolist(), replay=replay,
                **info, **score)


def _stats(worlds):
    n = len(worlds)
    first = [w['first'] for w in worlds if w['first'] is not None]
    actions = [a for w in worlds for a in w['actions']]
    isolated = sum(int(a['source_site'] is not None)+int(a['site'] is not None) for a in actions)
    searches = [w['search'] for w in worlds if w['search']]
    stats = dict(worlds=n, ready=sum(w['status'] == 'ready' for w in worlds),
                 active=len(searches), initial=sum(w['binary'] for w in worlds),
                 multiple=sum(w['multiple'] for w in worlds),
                 largest=max(w['largest'] for w in worlds),
                 incomparable=sum(d['incomparable'] for d in searches),
                 exact_search=sum(all(a['exact'] for a in d['commands']) for d in searches),
                 max_states=max((a['states'] for d in searches for a in d['commands']), default=0),
                 calibration_grains=sum(a['grains'] for a in actions),
                 calibration_transitions=24*n+isolated, isolated=isolated,
                 first_boards=len(first), first_grains=sum(p['grains'] for p in first),
                 scores={}, paired={})
    values = {}
    for j, name in enumerate(METHODS):
        probes = [w['probes'][name] for w in worlds if w['probes'][name] is not None]
        sites = np.array([w['sites'][j] for w in worlds])
        errors = np.array([w['mistakes'][j] for w in worlds])
        paths = np.array([w['errors'][j] for w in worlds]) == 0
        s = dict(boards=len(probes), grains=sum(p['grains'] for p in probes),
                 transitions=stats['calibration_transitions']+len(first)+len(probes),
                 bits=sum(w['bits'][name] for w in worlds if w['status'] == 'ready'),
                 gain=sum(p['gain'] for p in probes), guarantee=sum(p['guarantee'] for p in probes),
                 sites=int(sites.sum()), certified=int((sites == 0).sum()),
                 incorrect_links=int(errors.sum()), exact_maps=int((errors == 0).sum()),
                 exact_paths=int(paths.sum()), false=sum(w['false'][j] for w in worlds),
                 replay=sum(w['replay'][j] for w in worlds))
        counts = np.array([w['counts'][j] for w in worlds])
        s['contributors'] = {}
        for i, metric in enumerate(patches.METRICS):
            hit, total = counts[:, i].T
            _check((hit >= 0).all() and (hit <= total).all())
            valid = total > 0
            s['contributors'][metric] = int(valid.sum())
            s[metric] = float((hit[valid]/total[valid]).mean()) if valid.any() else None
        stats['scores'][name] = s
        values[name] = dict(resolved=-sites, paths=paths.mean(1), links=1-errors/(2*N*N))
        if name != 'planned':
            stats['paired'][name] = {k: next_hidden._paired(v-values[name][k])
                                     for k, v in values['planned'].items()}
    return stats


def _decision(stats, worlds):
    main, shuffled = stats['coupled'], stats['shuffled']
    n = main['worlds']
    scores = main['scores']
    p, old = scores['planned'], scores['prior']
    matched = ('margin', 'random', 'roots', 'repeat')
    decision = dict(
        exposure=main['active'] >= .90*n and old['bits'] >= 200*n and main['multiple'] >= 10*n,
        budget=all(all(prior._cost(w, name) == prior._cost(w, 'planned') for name in matched)
                   and all(not (a['source_site'] is not None and a['site'] is not None)
                           for a in w['actions']) for w in worlds),
        grouping=all(g['ready'] == g['worlds'] and g['exact_search'] == g['active']
                     for g in stats.values()),
        certainty=all(s['false'] == 0 and s['replay'] == 0
                      for g in stats.values() for s in g['scores'].values()),
        coverage=p['bits'] <= .10*old['bits'] and p['sites'] <= .10*old['sites']
                 and p['grains'] == p['gain'] == old['bits']-p['bits']
                 and p['guarantee'] == old['sites']-p['sites'],
        comparison=all(main['paired'][k]['resolved']['supported'] for k in matched)
                   and p['sites'] <= scores['all']['sites'] and p['grains'] < scores['all']['grains'],
        forecast=p['exact_paths'] >= .50*2*n and main['paired']['prior']['paths']['supported'],
        transfer=shuffled['active'] >= .90*shuffled['worlds']
                 and shuffled['scores']['planned']['bits'] <= .10*shuffled['scores']['prior']['bits'],
        control=all(stats[g]['scores']['planned']['boards'] == 0
                    and stats[g]['scores']['planned']['incorrect_links'] == 0
                    for g in ('ordinary', 'separated')))
    decision['passed'] = all(decision.values())
    return decision


def run(seed, pilot=False):
    graph = design.frozen()
    groups = (GROUPS+('coupled',))*(2 if pilot else 24)
    worlds = [_trial(seed+i, g, graph) for i, g in enumerate(groups)]
    stats = {g: _stats([w for w in worlds if w['group'] == g]) for g in GROUPS}
    deps = (prior, prior.repair, measure, prior.parity, prior.harmonic, components, select)
    sources = {**prior.repair._sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                             for m in deps}}
    return dict(seed=seed, pilot=pilot, methods=list(METHODS), sources=sources, stats=stats,
                worlds=worlds, digest=shared_run.digest(worlds), decision=_decision(stats, worlds))


def verify(r):
    _check(r == run(r['seed'], r['pilot']))

