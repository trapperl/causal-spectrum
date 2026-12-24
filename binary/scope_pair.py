"""118. Plan both observations before the first response."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import pair_challenge as challenge
import scope_coloring as coloring
import scope_components as components
import scope_design as design
import scope_groups as previous
import scope_inquiry as inquiry
import scope_measure as measure
import scope_observe as prior
import scope_patches as patches
import scope_represent as select
import scope_stencil as stencil
import shared_run
import stencil_world as world


N = world.N
GROUPS = ('coupled', 'shuffled', 'double', 'ring', 'separated', 'ordinary')
METHODS = ('joint', 'prior', 'early', 'random', 'first')
RING = (((-5, -6), (-1, -4), (-5, 6)), ((3, 3), (-3, -6), (-5, 2)))


def _check(ok):
    if not ok:
        raise ValueError('Invalid two-board evidence')


def _setting(seed, group):
    if group == 'ring':
        swap = np.random.default_rng([seed, 118001]).integers(2)
        return RING[::-1] if swap else RING, patches._field(seed+50000)
    truth, target = prior._setting(seed, 'coupled' if group == 'shuffled' else group)
    if group == 'shuffled':
        target = np.random.default_rng([seed, 117002]).permutation(target.ravel()).reshape(N, N)
    return truth, target


def _eligible(views, model):
    """Accept already connected groups when each affected arrival is affine."""
    for v, targets in zip(views, model.targets, strict=True):
        a, b = targets.T
        varying = a != b
        if np.bincount(targets[varying].ravel()).max(initial=0) > 2:
            return False
        for x in v.x.reshape(4, -1):
            send = x == 1
            fixed = np.bincount(a[send & ~varying], minlength=N*N)
            possible = np.bincount(targets[send & varying].ravel(), minlength=N*N)
            if ((x == 0) & (possible > 0) & (possible+fixed > 2)).any():
                return False
    return True


def _summary(parts):
    return dict(bits=len(parts), sites=sum(map(len, parts)), digest=shared_run.digest(parts))


def _adaptive(model, base, groups, observe, early):
    """117 planned arm, optionally compressing its first panel at calibration."""
    sites = np.flatnonzero(base[1])
    supported = previous._supported(model, sites)
    if early:
        sites = np.array([g[0] for g in groups], int)
    if not len(sites):
        return []
    first = measure._best(model, sites, base[2], True)
    panels = [(first.bit, first.x)]
    if supported or early:
        updated = previous._advance(model, first.bit, first.x, observe(first.bit, first.x))
        result = updated.update()
        remaining = previous._groups(updated, result)
        if remaining:
            # 117 uses randomness for its unused random comparator only.
            plans, _ = select.plan(remaining, model.targets, result[2], first.bit,
                                   np.random.default_rng(0))
            second = plans['planned']
            panels.append((second.bit, coloring._board(list(second.origins))))
    return panels


def _learn(views, offsets, pins, baseline, rng, step):
    """Angles, sites and probes are inferred from the measured history only."""
    model, status = measure.deduce(views, offsets, pins, baseline)
    if model is None or not _eligible(views, model):
        old = np.stack([r for r, _, _ in baseline])
        pending = np.ones(N*N, bool)
        arms = {k: dict(panels=[], bits=None, sites=N*N, digest=None,
                        open=prior._packed(pending), predicted=[]) for k in METHODS}
        return ({k: (old, pending, []) for k in METHODS},
                dict(status='unsupported', reason=status if model is None else 'fan-in',
                     initial=_summary(()), plan=dict(kind='unsupported'), arms=arms))
    base = model.update()
    groups = previous._groups(model, base)
    # These plans, including the matched shuffle, are immutable decisions
    # before any follow-up. Arrival predictions omit even the first answer.
    pair, proof = coloring.design(model, groups)
    plans = dict(joint=pair, random=coloring.shuffle(pair, rng), first=pair[:1])
    certificates = {name: coloring.forecast(model, plan) for name, plan in plans.items()}
    cache = {}
    def observe(b, x):
        key = b, x.tobytes()
        if key not in cache:
            cache[key] = step(b, x)
        return cache[key]

    plans['prior'] = _adaptive(model, base, groups, observe, False)
    if previous._supported(model, np.flatnonzero(base[1])):
        # All starting components are singletons, so both schedules coincide.
        plans['early'] = plans['prior']
    else:
        plans['early'] = _adaptive(model, base, groups, observe, True)
    maps, arms, decoded = {}, {}, {}
    for name in METHODS:
        key = tuple((b, x.tobytes()) for b, x in plans[name])
        if key not in decoded:
            current = model
            records, evidence = [], []
            for b, x in plans[name]:
                y = observe(b, x)
                current = previous._advance(current, b, x, y)
                records.append(dict(bit=b, x=prior._packed(x), xy=grid._hash(x, y),
                                    grains=int(x.sum())))
                evidence.append((b, x, y))
            result = current.update() if records else base
            parts = previous._groups(current, result)
            record = dict(panels=records, open=prior._packed(result[1]), **_summary(parts))
            decoded[key] = (result[0], result[1], evidence), record
        maps[name], rec = decoded[key]
        arms[name] = dict(rec, predicted=certificates.get(name))
        if certificates.get(name):
            bits, sites = certificates[name][-1]
            _check(rec['bits'] <= bits and rec['sites'] <= sites)
    options = (3*model.labels[:, 0]+model.labels[:, 1]).astype('u1')
    return maps, dict(status='ready', order=model.info['order'], options=options.tobytes().hex(),
                      initial=_summary(groups), plan=proof, arms=arms)


def _trial(seed, group, graph):
    truth, target = _setting(seed, group)
    views, offsets, pins, actions, baseline = prior._calibrate(seed, group, graph, truth, target)
    maps, info = _learn(views, offsets, pins, baseline, np.random.default_rng([seed, 118003]),
                        lambda b, x: world.step(x, target, truth[b]))
    routes = np.array([maps[k][0] for k in METHODS], dtype='<i4')
    start = patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=world.STEPS, dtype='u1')
    paths = [stencil.forecast(graph, r, start, cmds) for r in routes]
    # The two planning contestants commit their entire endpoint tables
    # before the evaluator reveals goals or scores a single trajectory.
    task = challenge.run(seed, graph, {k: maps[k][0] for k in ('joint', 'prior')}, target, truth)
    score = world.score(target, truth, start, cmds, paths)
    actual = np.array([design.indices(t, target) for t in truth])
    wrong = routes != actual
    for j, name in enumerate(METHODS):
        panels = [(b, v.x, v.y) for b, v in enumerate(views)]+maps[name][2]
        replay = int(sum((design.predict(graph, x, routes[j, b], b) != y).sum()
                         for b, x, y in panels))
        info['arms'][name].update(false=int((wrong[j] & ~maps[name][1]).sum()), replay=replay)
    for t, a in zip(truth, actions, strict=True):
        a['truth'] = inquiry._pairs(t)
    return dict(group=group, actions=actions, inputs=grid._hash(start, cmds), maps=grid._hash(routes),
                mistakes=wrong.sum((1, 2)).tolist(), challenge=task, **info, **score)


def _cost(arm):
    return [p['grains'] for p in arm['panels']]


def _complete(arm):
    return arm['bits'] == 0 and arm['sites'] == 0


def _stats(worlds):
    n = len(worlds)
    actions = [a for w in worlds for a in w['actions']]
    isolated = sum(int(a['site'] is not None)+int(a['source_site'] is not None) for a in actions)
    stats = dict(worlds=n, ready=sum(w['status'] == 'ready' for w in worlds),
                 initial_sites=sum(w['initial']['sites'] for w in worlds),
                 initial_bits=sum(w['initial']['bits'] for w in worlds),
                 connected=sum(w['initial']['sites'] > w['initial']['bits'] for w in worlds),
                 designs={key: sum(w['plan']['kind'] == key for w in worlds)
                          for key in ('done', 'single', 'stripes', 'mixed', 'unsupported')},
                 calibration_grains=sum(a['grains'] for a in actions),
                 calibration_transitions=24*n+isolated, isolated=isolated,
                 scores={}, paired={}, challenge=challenge.summarize([w['challenge'] for w in worlds]))
    values = {}
    for j, k in enumerate(METHODS):
        arms = [w['arms'][k] for w in worlds]
        hits = np.array([w['errors'][j] for w in worlds]) == 0
        certified = np.array([_complete(a) for a in arms])
        errors = np.array([w['mistakes'][j] for w in worlds])
        boards = sum(len(a['panels']) for a in arms)
        s = dict(boards=boards, grains=sum(sum(_cost(a)) for a in arms),
                 transitions=stats['calibration_transitions']+boards,
                 sites=sum(a['sites'] for a in arms), certified=int(certified.sum()),
                 exact_paths=int(hits.sum()), exact_maps=int((errors == 0).sum()),
                 incorrect_links=int(errors.sum()), false=sum(a['false'] for a in arms),
                 replay=sum(a['replay'] for a in arms))
        if k in ('joint', 'random'):
            s['precertified'] = sum(w['status'] == 'ready' and
                                    (not w['initial']['bits'] or a['predicted'][-1] == [0, 0])
                                    for w, a in zip(worlds, arms, strict=True))
        counts = np.array([w['counts'][j] for w in worlds])
        s['contributors'] = {}
        for i, metric in enumerate(patches.METRICS):
            hit, total = counts[:, i].T
            _check((hit >= 0).all() and (hit <= total).all())
            valid = total > 0
            s['contributors'][metric] = int(valid.sum())
            s[metric] = float((hit[valid]/total[valid]).mean()) if valid.any() else None
        stats['scores'][k] = s
        values[k] = dict(certified=certified.astype(float), paths=hits.mean(1),
                         links=1-errors/(2*N*N))
        if k != 'joint':
            stats['paired'][k] = {metric: next_hidden._paired(v-values[k][metric])
                                  for metric, v in values['joint'].items()}
    return stats


def _matched(w):
    a = w['arms']
    panels = a['joint']['panels']
    shuffled = a['random']['panels']
    def sites(rows):
        return sorted(i for p in rows for i in np.flatnonzero(
            np.unpackbits(np.frombuffer(bytes.fromhex(p['x']), 'u1'))).tolist())
    return (all(len(arm['panels']) <= 2 for arm in a.values())
            and all(not (v['site'] is not None and v['source_site'] is not None) for v in w['actions'])
            and [(p['bit'], p['grains']) for p in panels] == [(p['bit'], p['grains']) for p in shuffled]
            and sites(panels) == sites(shuffled) and a['first']['panels'] == panels[:1])


def _decision(stats, worlds, task):
    hard = [stats['coupled'], stats['shuffled']]
    ring = stats['ring']
    joint = task['scores']['joint']
    decision = dict(
        exposure=all(g['initial_bits'] >= 500*g['worlds'] and
                     g['designs']['stripes'] >= .90*g['worlds'] for g in hard),
        budget=all(_matched(w) for w in worlds)
               and all(sum(_cost(w['arms']['joint'])) == w['initial']['bits'] for w in worlds),
        proof=all(g['ready'] == g['worlds'] == g['scores']['joint']['precertified']
                  == g['scores']['joint']['certified'] for g in stats.values()),
        correctness=all(g['scores']['joint']['exact_paths'] == 2*g['worlds']
                        and g['scores']['joint']['incorrect_links'] == 0
                        and all(not s['false'] and not s['replay'] for s in g['scores'].values())
                        for g in stats.values()),
        comparison=all(g['paired'][k]['certified']['supported'] for g in hard
                       for k in ('prior', 'early', 'random')),
        transfer=all(stats['shuffled']['paired'][k]['paths']['supported'] for k in ('prior', 'random')),
        early=ring['connected'] > 0 and ring['scores']['early']['grains'] < ring['scores']['prior']['grains']
              and ring['scores']['early']['certified'] == ring['worlds'],
        control=stats['ordinary']['scores']['joint']['boards'] == 0
                and all(len(w['arms']['joint']['panels']) <= 1 for w in worlds
                        if w['group'] == 'separated'),
        planning=joint['exact_goals'] == task['goals'] and joint['exact_endpoints'] == task['endpoints'])
    decision['passed'] = all(decision.values())
    return decision


def run(seed, pilot=False):
    graph = design.frozen()
    groups = (GROUPS+('coupled',))*(2 if pilot else 24)
    worlds = [_trial(seed+i, group, graph) for i, group in enumerate(groups)]
    stats = {g: _stats([w for w in worlds if w['group'] == g]) for g in GROUPS}
    task = challenge.summarize([w['challenge'] for w in worlds])
    deps = (previous, prior, prior.repair, measure, prior.parity, prior.harmonic, components,
            select, coloring, challenge)
    sources = {**prior.repair._sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                             for m in deps}}
    return dict(seed=seed, pilot=pilot, methods=list(METHODS), sources=sources, stats=stats,
                worlds=worlds, digest=shared_run.digest(worlds), challenge=task,
                finite=coloring.finite_check(), decision=_decision(stats, worlds, task))


def verify(r):
    _check(r == run(r['seed'], r['pilot']))

