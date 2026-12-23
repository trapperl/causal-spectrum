"""019–023. Matched experiments in online learning and symbolic motion."""
from collections import Counter
from time import perf_counter

import numpy as np

from glide_experiment import _count, _distance, _merge, _paired, blank, fingerprint, fixture
import glide_scene as env
import glide_vision as vision
import glide_model as gm
from glide_plan import CANDIDATES
import inquiry_flight as flight
import inquiry_scene as scene
import inquiry_math as laws
import inquiry_refine as refine
import inquiry_plan as plan
import inquiry_jepa as jepa


FUTURES = 16
ARMS = {'021': ('symbolic', 'old', 'dense', 'rational'),
        '022': ('transfer', 'cold', 'wrong', 'copy', 'old')}
SUBSETS = ('forecast1', 'forecast4', 'forecast8', 'precise8', 'supported', 'saturating', 'null')


def groups(study):
    if study in ('019', '020'):
        return flight.groups(study)
    if study == '023':
        result = jepa.GROUPS.copy()
    else:
        result = dict.fromkeys(SUBSETS, ARMS[study])
        if study == '021':
            result['structure'] = ('exact', 'coefficient', 'clean', 'refined', 'spurious')
    result['goal'] = result['fine'] = ('transfer', 'cold') if study == '022' else ('symbolic', 'old')
    return result


def columns(study):
    return [g+'/'+arm for g, arms in groups(study).items() for arm in arms]


def contrasts(study):
    if study in ('019', '020'):
        return flight.contrasts(study)
    pairs = {}
    for key, arms in groups(study).items():
        if key == 'structure':
            continue
        pairs[key] = [(arms[0], arm) for arm in arms[1:]]
        if study == '021' and key in SUBSETS:
            pairs[key].extend([('rational', 'old'), ('rational', 'dense')])
    if study == '023':
        pairs.update(jepa.CONTRASTS)
    return pairs


def comparisons(study):
    return 625 + (flight.comparisons(study) if study in ('019', '020') else 2*32*625)


def _start(w, detector, size, part):
    n = len(w['bg'])
    rng = env.stream(w['base'], part)
    p0 = rng.uniform(0., 32., (n, size, 2))
    v0 = rng.uniform(-1., 1., p0.shape)
    p, v = scene.step(w, p0, v0, np.zeros((n, size), int))
    frames = vision.render(w['bg'], np.stack((p0, p), 2).reshape(n, -1, 2), rng)
    xy, seen = vision.encode(detector, frames)
    start, end = xy[:, ::2], xy[:, 1::2]
    return p, v, end, gm.wrap(end-start), seen[:, ::2] & seen[:, 1::2]


def _forecasts(w, models, rich, guard):
    n = len(w['bg'])
    detector = next(iter(models.values()))['detector']
    p, v, xy, speed, ok = _start(w, detector, FUTURES, 2100)
    # A shift from independent commands in discovery to repeated commands.
    actions = env.stream(w['base'], 2101).integers(5, size=(4, n, FUTURES)).repeat(2, 0)
    paths = {k: (xy, speed) for k in models}
    totals = {k: {} for k in SUBSETS}
    hits = {}
    for t, a in enumerate(actions, 1):
        guard()
        p, v = scene.step(w, p, v, a)
        for name, model in models.items():
            if name == 'rational':
                paths[name] = refine.move(model, rich, *paths[name], a)
            else:
                mode = name if name in ('old', 'dense') else 'symbolic'
                paths[name] = laws.move(model, *paths[name], a, mode)
            if t in (1, 4, 8):
                d = _distance(paths[name][0], p)
                match = ok & (d <= (.1 if t == 1 else 1.))
                totals['forecast'+str(t)][name] = _count(match)
                if t == 8:
                    hits[name] = match.sum(axis=1)
                    totals['precise8'][name] = _count(ok & (d <= .25))
                    for group, mask in [('supported', w['kind'] >= 2),
                                        ('null', w['kind'] == 0), ('saturating', w['kind'] == 1)]:
                        totals[group][name] = _count(match[mask])
    return totals, hits


def _terms(codes, coeff):
    return {tuple(code): w for code, w in zip(codes, coeff) if any(code[:2])}


def _structure(w, model, rich, hits, trace):
    exact, close, clean, refined, spurious = [], [], [], [], []
    def items(terms):
        return [dict(code=list(map(int, k)), coef=v.tolist()) for k, v in terms.items()]
    for i, kind in enumerate(w['kind']):
        truth = _terms(w['code'][i], w['coeff'][i])
        found = _terms(model['code'][i], model['weights'][i, 9:])
        entry = rich[i]
        j = entry['index']
        if kind >= 2:
            same = truth.keys() == found.keys()
            exact.append(same)
            close.append(same and all(np.max(abs(truth[k]-found[k])) <= .05 for k in truth))
        if kind == 0:
            clean.append(not found)
        (refined if kind == 1 else spurious).append(j >= 0)
        if trace is not None:
            correction = None if j < 0 else dict(code=model['code'][i, j].tolist(),
                        u=entry['weights'][9+j], b=entry['weights'][12], c=entry['denominator'])
            trace.setdefault('equations', []).append(dict(base=w['base'], index=i,
                kind=scene.KINDS[kind], truth=items(truth), found=items(found),
                refinement=correction, hits={name: int(row[i]) for name, row in hits.items()}))
    return {k: _count(x) for k, x in dict(exact=exact, coefficient=close, clean=clean,
                                          refined=refined, spurious=spurious).items()}


def _goal(w, arms, models, torch, verify, guard):
    """Matched visual feedback, identical goals and sensor noise in both arms."""
    n, base = len(w['bg']), w['base']
    detector = models[arms[0]]['detector']
    p, v, xy, speed, seen = _start(w, detector, 1, 2110)
    if not seen.all():
        raise ValueError('Missing warm observation')
    target = env.stream(base, 2111).uniform(0., 32., (n, 1, 2))
    goal, seen = vision.encode(detector, vision.render(w['bg'], target, env.stream(base, 2112)))
    if not seen.all():
        raise ValueError('Missing visual goal')
    weights, codes = [], []
    for name in arms:
        m = models[name]
        weights.append(m['weights'] if name != 'old' else np.pad(m['old'], ((0,0),(0,3),(0,0))))
        codes.append(m['code'] if name != 'old' else np.zeros_like(m['code']))
    weights, codes = np.concatenate(weights), np.concatenate(codes)
    xy, speed, goal = (np.tile(z[:, 0], (2, 1)) for z in (xy, speed, goal))
    states = [(p[:, 0], v[:, 0]) for _ in arms]
    elapsed, count = 0., 0
    errors = {k: [] for k in arms}
    for t in range(32):
        guard()
        tic = perf_counter()
        costs = plan.costs(weights, codes, xy, speed, goal, torch, verify)
        actions = CANDIDATES[costs.argmin(1), 0]
        elapsed += perf_counter()-tic
        count += costs.size
        points = []
        for j, (name, a) in enumerate(zip(arms, np.split(actions, 2))):
            states[j] = scene.step(w, *states[j], a)
            pos = states[j][0]
            frame = vision.render(w['bg'], pos[:, None], env.stream(base, 2120+t))
            estimate, seen = vision.encode(detector, frame)
            if not seen.all():
                raise ValueError('Missing flight observation')
            points.append(estimate[:, 0])
            if t >= 24:
                errors[name].append(_distance(pos, target[:, 0]))
        updated = np.concatenate(points)
        speed, xy = gm.wrap(updated-xy), updated
    return {g: {k: _count(np.array(row) <= radius) for k, row in errors.items()}
            for g, radius in [('goal', 1.), ('fine', .5)]}, elapsed, count


def _motion(study, base, n, torch, verify, guard, trace):
    start = perf_counter()
    w = scene.world(base, n)
    data = scene.discovery(w, 256)
    guard()
    tic = perf_counter()
    model = laws.fit(*data, dense=study == '021')
    fit = perf_counter()-tic
    rich = None
    if study == '022':
        w = scene.world(base+20000, n, related=w)
        data = scene.discovery(w, 28)
        guard()
        tic = perf_counter()
        cold = laws.fit(*data)
        transfer = laws.fit(*data, support=model['code'])
        wrong = laws.fit(*data, support=np.roll(model['code'], 1, axis=0))
        copied = dict(model, detector=cold['detector'])
        models = dict(transfer=transfer, cold=cold, wrong=wrong, copy=copied, old=cold)
        fit += perf_counter()-tic
        export = dict(motion=laws.export(transfer))
    else:
        models = dict(symbolic=model, old=model)
        export = dict(motion=laws.export(model))
        if study == '021':
            tic = perf_counter()
            rich = refine.fit(model, *data)
            fit += perf_counter()-tic
            models.update(rational=model, dense=model)
            export.update(refinement=rich[0])
    guard()
    if study == '023':
        totals, attachment, training = jepa.run(base, w, model, guard)
        fit += training
        export.update(attachment=attachment)
    else:
        totals, hits = _forecasts(w, models, rich, guard)
        if study == '021':
            totals['structure'] = _structure(w, model, rich, hits, trace)
    goals, planning, count = _goal(w, groups(study)['goal'], models, torch, verify, guard)
    totals.update(goals)
    return totals, export, dict(fit=fit, planning=planning, other=perf_counter()-start-fit-planning), count


def block(study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    guard()
    core = fixture(base, n, torch, verify)
    run = flight.run if study in ('019', '020') else _motion
    totals, model, times, count = run(study, base, n, torch, verify, guard, trace=trace)
    count += core['count']
    schema = groups(study)
    if (count != n*comparisons(study) or totals.keys() != schema.keys()
            or any(set(totals[k]) != set(arms) for k, arms in schema.items())):
        raise ValueError('Missing score or planning query')
    scores = [totals[g][a]['correct'] for g, arms in schema.items() for a in arms]
    return dict(study=study, base=base, per_condition=n, comparisons=count,
                model=model, scores=scores, totals=totals, core=core), times


def accumulate(progress, record):
    study = progress.setdefault('study', record['study'])
    totals = record['totals']
    if (record['study'] != study or record['scores'] !=
            [totals[g][m]['correct'] for g, methods in groups(study).items() for m in methods]):
        raise ValueError('Block scores disagree')
    for g, pairs in contrasts(study).items():
        for left, right in pairs:
            a, b = totals[g][left], totals[g][right]
            key = f'{g}/{left}-{right}'
            stat = progress['paired'].setdefault(key, Counter())
            if a['n'] != b['n'] or (stat and stat['n'] != stat['blocks']*a['n']):
                raise ValueError('Unmatched block counts')
            delta = a['correct'] - b['correct']
            stat.update(blocks=1, gain=delta, squares=delta**2, n=a['n'],
                        wins=int(delta > 0), ties=int(delta == 0))
    _merge(progress['totals'], totals)
    progress['completed'] += 1
    progress['scores'].append(record['scores'])
    progress['signatures'].append(fingerprint(record['core']))


def summarize(progress):
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                block_digests=progress['signatures'],
                score_columns=columns(progress['study']) if progress['completed'] else [],
                block_scores=progress['scores'], totals=progress['totals'],
                rates={g: {m: round(t['correct']/t['n'], 8) for m, t in arms.items()}
                       for g, arms in progress['totals'].items()},
                paired={name: _paired(row) for name, row in progress['paired'].items()})
