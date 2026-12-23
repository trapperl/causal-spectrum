"""026. One-probe recall, rejection of stale equations, and movement to a goal."""
from collections import Counter
from time import perf_counter

import numpy as np

import archive_memory as memory
import archive_scene as scene
import glide_scene as env
import scientist_experiment as study24
import scientist_model as sm
import scientist_plan as plan
from glide_experiment import blank, fixture, fingerprint, _count, _merge, _paired


ARMS = ('gate', 'active', 'wide', 'forced', 'cold', 'recent')
SETS = ('all',) + scene.KINDS
GROUPS = {p+'_'+s: ARMS for p in ('first', 'second', 'goal', 'precise') for s in SETS}
GROUPS.update({p+'_'+s: ('gate', 'forced') for p in ('use1', 'use2', 'harm1', 'harm2')
               for s in scene.KINDS})
GROUPS.update({p: ('gate', 'forced') for p in ('correct1', 'correct2')})
GROUPS.update(coverage=('active_full', 'saved_full', 'all_old'),
              events=('add', 'revise', 'retain', 'skip', 'evict'))
GROUPS.update({'decision_'+s: ('neither', 'first_only', 'second_only', 'both')
               for s in scene.KINDS})
CONTRASTS = {k: [(names[0], a) for a in names[1:]] for k, names in GROUPS.items()
             if k not in ('events', 'coverage') and not k.startswith('decision_')}
COLUMNS = [k+'/'+a for k, names in GROUPS.items() for a in names]


def columns(study):
    return COLUMNS


def contrasts(study):
    return CONTRASTS


def comparisons(study):
    return 625*(5+len(ARMS))


def _train(base, n, planner, guard, trace):
    # Batched adaptive acquisition. Individual trajectories do not exchange data.
    w = scene.worlds(base, n)
    dark = scene.shutter(w, base, 6100)
    bot = sm.Scientist(n)
    seconds = 0.
    for t in range(4):
        guard()
        idx = planner.probe(bot)
        frames = scene.record(w, plan.ACTIONS[idx], base, 6101+t)
        start = perf_counter()
        bot.update(idx, sm.observe(dark, frames))
        seconds += perf_counter()-start
    audit = study24._heldout([bot.trials], n, base, 6105, 1)[:, 0]
    frames = scene.record(w, plan.ACTIONS[audit], base, 6106)
    start = perf_counter()
    observed = sm.observe(dark, frames)
    indices, readings = np.stack(bot.trials, 1), np.stack(bot.readings, 1)
    store, actions = memory.Archive(), []
    for i in range(n):
        if i % 8 == 0:
            guard()
        evt = store.update(bot.curve[i], indices[i], readings[i], audit[i], observed[i])
        actions.append(evt['action'])
        if trace is not None:
            trace.setdefault('events', []).append(dict(evt, family=str(w['family'][i])))
    return store, np.asarray(actions), seconds+perf_counter()-start


def _panel(base, n):
    w = scene.worlds(base, n, panel=True)
    dark = scene.shutter(w, base, 6200)
    trials, readings = [], []
    for j, choice in enumerate(memory.TRIALS):
        ix = np.full(n, choice, int)
        frames = scene.record(w, plan.ACTIONS[ix], base, 6201+j)
        trials.append(ix)
        readings.append(sm.observe(dark, frames))
    path = study24._heldout([trials], n, base, 6204, 64)
    targets = env.stream(base, 6205).uniform(-1.75, 1.75, n)
    return w, np.stack(readings, 1), path, targets


def _measure(store, readings):
    # Complete the first pass before the model sees the second probe.
    decisions = []
    for k in (1, 2):
        data = readings[:, :k].copy()
        result = memory.read(store, data)
        result.update(memory.controls(store, data))
        decisions.append(result)
    return decisions


def _cosines(store, truth):
    """Scoring only. Absolute cosine removes gain and sign ambiguity."""
    def unit(x):
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))
    if not store.saved:
        return np.zeros((len(truth), 0))
    g = np.stack([sm.evaluate(row['op'])[1:31] for row in store.saved])
    return abs(unit((truth-sm.GRID)[:, 1:31]) @ unit(g).T)


def _score(store, panel, decisions, planner, guard, trace):
    w, _, paths, target = panel
    n = len(target)
    masks = {s: w['kind'] == s for s in scene.KINDS}
    masks['all'] = np.ones(n, bool)
    first, second = decisions
    choices = {}
    for arm in ARMS:
        guard()
        choices[arm] = planner.goal(first[arm], target)
    actual = {a: scene.motion(w, plan.ACTIONS[v])[:, -1] for a, v in choices.items()}
    final = scene.motion(w, plan.ACTIONS[paths])[..., -1]
    design = sm.DESIGN[paths, -1]
    truth = scene.response(w, np.broadcast_to(sm.GRID, (n, 33)))
    cosine = _cosines(store, truth)
    archived = np.array([s['id'] for s in store.saved], int)
    totals = {}
    hits = []
    for k, outcome in enumerate(decisions, 1):
        right = {}
        for a in ARMS:
            pred = np.einsum('ntj,nj->nt', design, outcome[a])
            right[a] = abs(pred-final) <= .025
        hits.append({a: r.sum(1) for a, r in right.items()})
        tag = 'first' if k == 1 else 'second'
        for s, mask in masks.items():
            totals[tag+'_'+s] = {a: _count(r[mask]) for a, r in right.items()}
        use = dict(gate=outcome['accepted'], forced=outcome['candidate'] != 0)
        match = ((cosine >= .98) & (outcome['candidate'][:, None] == archived)).any(axis=1)
        totals[f'correct{k}'] = {a: _count((v & match)[masks['return']]) for a, v in use.items()}
        for s in scene.KINDS:
            mask = masks[s]
            totals[f'use{k}_'+s] = {a: _count(v[mask]) for a, v in use.items()}
            # A loss of at least seven of 64 forecasts is more than ten points.
            totals[f'harm{k}_'+s] = {
                a: _count((v & (hits[-1][a]+7 <= hits[-1]['active']))[mask]) for a, v in use.items()}
    for s, mask in masks.items():
        totals['goal_'+s] = {a: _count(abs(x[mask]-target[mask]) <= .10)
                             for a, x in actual.items()}
        totals['precise_'+s] = {a: _count(abs(x[mask]-target[mask]) <= .025)
                                for a, x in actual.items()}
    code = first['accepted'].astype(int) + 2*second['accepted']
    for s in scene.KINDS:
        totals['decision_'+s] = {a: _count(code[masks[s]] == j)
                                 for j, a in enumerate(GROUPS['decision_'+s])}
    totals['coverage'] = dict(active_full=_count([len(store.live.slots) == 4]),
                              saved_full=_count([len(store.saved) == 4]),
                              all_old=_count([(cosine[masks['return']] >= .98).any(axis=1).all()]))
    if trace is not None:
        trace['tests'] = [dict(t=i+1, kind=str(w['kind'][i]), family=str(w['family'][i]),
            candidate=int(first['candidate'][i]), accepted=bool(first['accepted'][i]),
            second=bool(second['accepted'][i]), truth=truth[i].tolist(),
            prediction=first['gate'][i].tolist(),
            actions=((plan.ACTIONS[choices['gate'][i]]-2)/2).tolist(),
            target=float(target[i]), actual=float(actual['gate'][i]),
            hits={a: int(v[i]) for a, v in hits[0].items()}) for i in range(n)]
    return totals


def block(study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    if study != '026' or n < 16 or n % 16:
        raise ValueError('Expected study 026 with balanced groups')
    guard()
    start = perf_counter()
    core = fixture(base, n, torch, verify)
    planner = study24.Planner(torch, verify)
    store, events, fit = _train(base, n, planner, guard, trace)
    model = store.export()
    # Always evaluate from the portable saved state, with no trainer references.
    frozen = memory.Archive.restore(model)
    panel = _panel(base, n)
    tick = perf_counter()
    decisions = _measure(frozen, panel[1])
    fit += perf_counter()-tick
    totals = _score(frozen, panel, decisions, planner, guard, trace)
    totals['events'] = {a: _count(events == a) for a in GROUPS['events']}
    count = core['count']+planner.count
    if (count != comparisons(study)*n or totals.keys() != GROUPS.keys()
            or frozen.export() != model
            or any(set(totals[g]) != set(arms) for g, arms in GROUPS.items())):
        raise ValueError('Incomplete computation or mutated library')
    scores = [totals[g][a]['correct'] for g, arms in GROUPS.items() for a in arms]
    times = dict(fit=fit, planning=planner.seconds, other=perf_counter()-start-fit-planner.seconds)
    return dict(study=study, base=base, per_condition=n, comparisons=count,
                model=model, scores=scores, totals=totals, core=core), times


def accumulate(progress, record):
    totals = record['totals']
    if record['scores'] != [totals[g][m]['correct'] for g in GROUPS for m in GROUPS[g]]:
        raise ValueError('Block scores disagree')
    for g, pairs in CONTRASTS.items():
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
                block_digests=progress['signatures'], score_columns=COLUMNS,
                block_scores=progress['scores'], totals=progress['totals'],
                rates={g: {m: round(t['correct']/t['n'], 8) for m, t in arms.items()}
                       for g, arms in progress['totals'].items()},
                paired={name: _paired(row) for name, row in progress['paired'].items()})
