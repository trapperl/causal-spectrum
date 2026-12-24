"""116. Learn the unresolved choices, then design one joint measurement."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import scope_consistency as solver
import scope_design as design
import scope_harmonic as harmonic
import scope_inquiry as prior
import scope_measure as measure
import scope_parity as parity
import scope_patches as patches
import scope_questions as questions
import scope_repair as repair
import scope_stencil as stencil
import shared_run
import stencil_world as world


N = world.N
SITES = np.arange(N*N)
GROUPS = ('separated', 'coupled', 'scrambled', 'double', 'ordinary')
METHODS = ('planned', 'old', 'deduced', 'smooth', 'random', 'blind', 'sparse', 'subset',
           'fixed', 'economy')


def _check(ok):
    if not ok:
        raise ValueError('Invalid observation study')


def _setting(seed, group):
    """Change the geometry, never filter by observations, learning or score."""
    target = patches._field(seed+50000)
    if group == 'scrambled':
        target = np.random.default_rng([seed, 116002]).permutation(target.ravel()).reshape(N, N)
    if group in ('double', 'ordinary'):
        return world.draw(seed), target
    rng = np.random.default_rng([seed, 116001])
    def pick(values):
        return int(rng.choice(values))

    def color(sign):
        return (pick((4, 5, 6))*sign, pick((-6, -3, 0, 3, 6)))

    def across():
        return (pick(range(-6, 7)), pick((-5, -4, -2, -1, 1, 2, 4, 5)))

    def blocked():
        sign = pick((-1, 1))
        return color(sign), across(), color(-sign)

    # Shared material 0 and the masked material 2 can both be blocked.
    # In the first family the other command has a six-column pattern.
    if group in ('separated', 'scrambled'):
        sign = pick((-1, 1))
        dy = pick(range(-6, 7))
        other = pick([i for i in range(-6, 7) if (i-dy) % 3 == 0])
        first = ((dy, sign*5), (other, -sign), (pick(range(-6, 7)), sign*pick((2, 3, 4))))
    else:
        first = blocked()
    pair = [first, blocked()]
    if rng.integers(2):
        pair.reverse()
    return pair, target


def _calibrate(seed, group, graph, truth, target):
    """Run exactly 115 active, with one optional isolated grain per command."""
    source = prior.source_field(seed, 0 if group == 'ordinary' else 1)
    views, offsets, pins, actions = [], [], [], []
    for bit, directions in enumerate(truth):
        x = patches._scenes(seed, 114002+bit, 8)
        if group != 'ordinary':
            x[:, source == 2] = 0
        v, _, a = repair.calibrate(seed, bit, graph, x,
                                   lambda z: world.step(z, source, directions),
                                   lambda z: world.step(z, target, directions))
        answer = questions.ask(a['site'], lambda z: world.step(z, target, directions))
        a['answer'] = list(answer) if answer is not None else None
        isolated = int(a['site'] is not None)+int(a['source_site'] is not None)
        a['grains'] = int((x == 1).sum()+v.x.sum())+isolated
        for key in ('random_site', 'rejected_site'):
            del a[key]
        actions.append(a)
        views.append(v)
        offsets.append(prior._update(v.known, answer))
        pins.append(None if answer is None else (a['site'], answer))
    baseline, _ = solver.repair(graph, views, offsets, pins)
    return views, offsets, pins, actions, baseline


def _packed(x):
    return np.packbits(x).tobytes().hex()


def _learn(views, offsets, pins, baseline, rng, observe):
    """Do not pass a field, a true stencil or a held-out start here."""
    old = np.stack([r for r, _, _ in baseline])
    pending = np.stack([~known for _, known, _ in baseline])
    maps = dict(old=(old, pending))
    probes = dict.fromkeys(METHODS)
    model, status = measure.deduce(views, offsets, pins, baseline)
    if model is None:
        for name in METHODS:
            if name != 'old':
                maps[name] = (old, np.ones_like(pending))
        return maps, probes, dict(status=status)

    smooth, unknown, weights, _ = model.update()
    deduced = model.update(spatial=False)[0]
    plans = measure.plan(model, unknown, weights, rng)
    info = dict(status=status, low=int((unknown & (weights <= 1/3)).sum()), **model.info)
    # The economy arm accepts provisional guesses only on locally predictable
    # layouts without a known obstruction. This is a heuristic decision.
    info['economize'] = bool(model.info['signal'] > .25 and min(model.info['packing']) == 0)
    donor = 'sparse' if info['economize'] else 'planned'
    if donor in plans:
        plans['economy'] = plans[donor]
    maps['deduced'] = deduced, np.stack([unknown]*2)
    maps['smooth'] = smooth, np.stack([unknown]*2)
    answers = {}
    for name in METHODS:
        if name in maps:
            continue
        if name not in plans:
            maps[name] = maps['deduced' if name == 'blind' else 'smooth']
            continue
        plan = plans[name]
        bit, x = plan.bit, plan.x
        mask = _packed(x)
        key = (bit, mask)
        if key not in answers:
            answers[key] = observe(bit, x)
        y = answers[key]
        routes, remaining, _, rank = model.update((bit, x, y), spatial=name != 'blind')
        _check(rank >= info['rank']+plan.gain
               and remaining.sum()+plan.guaranteed <= unknown.sum()
               and remaining.sum() >= info['packing'][bit])
        maps[name] = routes, np.stack([remaining]*2)
        probes[name] = dict(bit=bit, x=mask, xy=grid._hash(x, y), grains=int(x.sum()),
                            guarantee=plan.guaranteed, gain=plan.gain, rank=rank,
                            kind=plan.kind, residue=plan.residue, direct=plan.direct)
    return maps, probes, info


def _trial(seed, group, graph):
    truth, target = _setting(seed, group)
    views, offsets, pins, actions, baseline = _calibrate(seed, group, graph, truth, target)
    maps, probes, info = _learn(views, offsets, pins, baseline,
                                np.random.default_rng([seed, 116003]),
                                lambda bit, x: world.step(x, target, truth[bit]))
    start = patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=world.STEPS, dtype='u1')
    routes = np.array([maps[name][0] for name in METHODS], dtype='<i4')
    paths = [stencil.forecast(graph, r, start, cmds) for r in routes]
    # No label, link or forecast scoring before every path is locked.
    score = world.score(target, truth, start, cmds, paths)
    actual = np.array([design.indices(t, target) for t in truth])
    wrong = routes != actual
    unresolved = np.array([maps[name][1] for name in METHODS])
    errors = wrong.sum((1, 2))
    replay = np.zeros(len(METHODS), int)
    for b, (v, a) in enumerate(zip(views, actions, strict=True)):
        a.update(truth=prior._pairs(truth[b]), complete=set(offsets[b]) == set(truth[b]))
        for j, name in enumerate(METHODS):
            replay[j] += (design.predict(graph, v.x, routes[j, b], b) != v.y).sum()
            probe = probes[name]
            if probe and b == probe['bit']:
                x = np.unpackbits(np.frombuffer(bytes.fromhex(probe['x']), 'u1')).reshape(N, N)
                guess = design.predict(graph, x, routes[j, b], b)
                replay[j] += (guess != world.step(x, target, truth[b])).sum()
    return dict(group=group, actions=actions, probes=probes, inference=info,
                inputs=grid._hash(start, cmds), maps=grid._hash(routes), mistakes=errors.tolist(),
                open={k: _packed(maps[k][1].any(0)) for k in METHODS},
                unresolved=unresolved.sum((1, 2)).tolist(), replay=replay.tolist(),
                false=(wrong & ~unresolved).sum((1, 2)).tolist(), **score)


def _cost(w, name):
    p = w['probes'][name]
    return (0, 0) if p is None else (1, p['grains'])


def _stats(worlds):
    n = len(worlds)
    # Scrambling can leave a layout without any interior motion. Skip
    # undefined IoU terms for that metric alone. All paths always count.
    counts = np.asarray([w['counts'] for w in worlds])
    hits, total = counts[..., 0], counts[..., 1]
    _check((hits >= 0).all() and (hits <= total).all()
           and (total[:, :, 2:4] == total[:, :1, 2:4]).all())
    crossings, collisions = total[:, 0, 2:4].sum(0).tolist()
    stats = dict(scores={}, links=n*2*N*N, crossings=crossings, collisions=collisions,
                 activity=sum(w['activity'] for w in worlds)/(n*2*N*N*world.STEPS))
    actions = [a for w in worlds for a in w['actions']]
    ready = [w['inference'] for w in worlds if w['inference']['status'] == 'ready']
    queries = sum(a['site'] is not None or a['source_site'] is not None for a in actions)
    stats.update(worlds=n, ready=len(ready), complete=sum(a['complete'] for a in actions),
                 initial_grains=sum(a['grains'] for a in actions),
                 initial_transitions=24*n+queries, queries=queries,
                 solo_links=sum(sum(d['solo']) for d in ready),
                 binary=sum(d['binary'] for d in ready),
                 independent=sum(d['independent'] for d in ready),
                 ambiguous=sum(d['independent'] > 0 for d in ready),
                 forced=sum(d['forced'] for d in ready),
                 rank=sum(d['rank'] for d in ready),
                 lower_bound=sum(min(d['packing']) for d in ready),
                 impossible=sum(min(d['packing']) > 0 for d in ready),
                 spatial=sum(d['signal'] > .25 for d in ready),
                 economize=sum(d['economize'] for d in ready))
    values = {}
    for j, name in enumerate(METHODS):
        cost = [_cost(w, name) for w in worlds]
        probes = [w['probes'][name] for w in worlds if w['probes'][name] is not None]
        boards, grains = map(sum, zip(*cost))
        s = stats['scores'][name] = dict(contributors={})
        for i, metric in enumerate(patches.METRICS):
            valid = total[:, j, i] > 0
            s['contributors'][metric] = int(valid.sum())
            s[metric] = float((hits[valid, j, i]/total[valid, j, i]).mean()) if valid.any() else None
        errors = np.array([w['mistakes'][j] for w in worlds])
        unresolved = np.array([w['unresolved'][j] for w in worlds])
        path_hits = np.array([w['errors'][j] for w in worlds]) == 0
        s.update(incorrect_links=int(errors.sum()), exact_paths=int(path_hits.sum()))
        s.update(boards=boards, grains=grains, transitions=stats['initial_transitions']+boards,
                 unresolved=int(unresolved.sum()), exact_worlds=int((errors == 0).sum()),
                 certified_worlds=int((unresolved == 0).sum()),
                 false=sum(w['false'][j] for w in worlds),
                 replay=sum(w['replay'][j] for w in worlds),
                 direct=sum(p['direct'] for p in probes),
                 guaranteed=sum(p['guarantee'] for p in probes),
                 rank_gain=sum(p['gain'] for p in probes),
                 residue=sum(p['residue'] is not None for p in probes),
                 pruned=sum(p['kind'] == 'pruned' for p in probes))
        values[name] = dict(paths=path_hits.mean(1),
                            links=1-errors/(2*N*N), coverage=1-unresolved/(2*N*N))
    gains = {}
    for left, right in [('planned', 'old'), ('planned', 'random'), ('planned', 'fixed'),
                        ('planned', 'blind'), ('smooth', 'deduced'), ('sparse', 'subset'),
                        ('economy', 'planned')]:
        gains[left+'_'+right] = {k: next_hidden._paired(v-values[right][k])
                                 for k, v in values[left].items()}
    stats['contrasts'] = gains
    return stats


def _decision(stats, worlds):
    main, hard, shuffled, control = [stats[k] for k in ('separated', 'coupled', 'scrambled', 'ordinary')]
    scores = main['scores']
    s = scores['planned']
    n = main['worlds']
    gains = main['contrasts']
    hard_scores = hard['scores']
    decision = dict(
        exposure=main['ambiguous'] >= .90*n and main['independent'] >= 100*n
                 and main['activity'] >= .05 and min(main['crossings'], main['collisions']) >= 50*n,
        budget=all(_cost(w, 'planned') == _cost(w, 'random') == _cost(w, 'fixed')
                   and _cost(w, 'sparse') == _cost(w, 'subset')
                   and all(not (a['site'] is not None and a['source_site'] is not None)
                           for a in w['actions']) for w in worlds),
        honest=all(s['false'] == 0 for g in stats.values() for k, s in g['scores'].items()
                   if k != 'old'),
        separation=s['unresolved'] <= .05*scores['deduced']['unresolved']
                   and s['exact_paths'] >= .95*2*n and s['replay'] == 0,
        advantage=all(gains['planned_'+name]['paths']['supported']
                      for name in ('old', 'random', 'fixed')),
        spatial=gains['smooth_deduced']['links']['supported']
                and gains['sparse_subset']['links']['supported'],
        obstruction=hard['impossible'] >= .90*hard['worlds']
                    and hard_scores['planned']['unresolved'] <= .60*hard_scores['deduced']['unresolved']
                    and hard_scores['planned']['unresolved'] >= 2*hard['lower_bound'],
        scrambled=shuffled['ambiguous'] >= .90*shuffled['worlds']
                  and shuffled['spatial'] <= .10*shuffled['worlds']
                  and shuffled['scores']['planned']['exact_paths'] >= .90*2*shuffled['worlds'],
        control=control['scores']['planned']['boards'] == 0
                and control['scores']['planned']['incorrect_links'] == 0)
    decision['passed'] = all(decision.values())
    return decision


def run(seed, pilot=False):
    graph = design.frozen()
    groups = (GROUPS+('separated',))*(2 if pilot else 24)
    worlds = [_trial(seed+i, g, graph) for i, g in enumerate(groups)]
    stats = {g: _stats([w for w in worlds if w['group'] == g]) for g in GROUPS}
    sources = {**repair._sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                       for m in (repair, measure, parity, harmonic)}}
    return dict(seed=seed, pilot=pilot, methods=list(METHODS), sources=sources,
                worlds=worlds, digest=shared_run.digest(worlds), stats=stats,
                decision=_decision(stats, worlds))


def verify(r):
    _check(r == run(r['seed'], r['pilot']))

