"""024. From active intervention to reusable mathematical operators."""
from collections import Counter
from time import perf_counter

import numpy as np

import glide_scene as env
from glide_experiment import blank, fixture, fingerprint, _count, _merge, _paired
import scientist_plan as plan
import scientist_scene as scene
import scientist_model as sm


ARMS = ('active', 'random', 'cold', 'fixed', 'raw', 'spread')
METRICS = ('after1', 'after2', 'after3', 'after4', 'single2', 'mix2', 'alien2',
           'linear2', 'early', 'recovered2', 'recovered4', 'single_use',
           'mix_use', 'alien_reject', 'null_reject', 'goals', 'late_mix',
           'early_precise', 'mix_precise', 'reject_linear')
GROUPS = dict.fromkeys(METRICS, ARMS)
GROUPS['same_data'] = ('active', 'no_library')
GROUPS['source'] = ('two', 'both_shapes', 'covered', 'check')
COLUMNS = [g+'/'+arm for g, arms in GROUPS.items() for arm in arms]
CONTRASTS = {k: [('active', a) for a in ARMS[1:]] for k in METRICS}
CONTRASTS['same_data'] = [('active', 'no_library')]
STEPS = 4
TEST = 64
GOALS = 8


def columns(study):
    return COLUMNS


def contrasts(study):
    return CONTRASTS


def comparisons(study):
    # Fixture, six source probes, four adaptive arms, eight goals per arm.
    return (1+6+4*STEPS+GOALS*len(ARMS))*625


def _scripted():
    """Fixed greedy D-optimal waveform design. No data or learned shapes."""
    cov = sm.hypotheses()[1][2]
    design = sm.DESIGN
    noise = (np.eye(4)+1)*.018**2
    choices = []
    for _ in range(STEPS):
        a = design @ cov
        system = a @ design.transpose(0, 2, 1)+noise
        j = int(np.linalg.slogdet(system)[1].round(10).argmax())
        choices.append(j)
        cov = cov-a[j].T @ np.linalg.solve(system[j], a[j])
    return choices


FIXED = _scripted()


class Planner:
    def __init__(self, torch, verify):
        self.torch, self.verify = torch, verify
        self.seconds, self.count = 0., 0

    def probe(self, scientist, spread=False):
        start = perf_counter()
        search = plan.scores if spread else plan.volume
        result = search(scientist.committee, self.torch, self.verify)
        selected = result.argmax(1)
        self.seconds += perf_counter()-start
        self.count += result.size
        return selected

    def goal(self, curve, target):
        start = perf_counter()
        result = plan.goals(curve, target, self.torch, self.verify)
        selected = result.argmin(1)
        self.seconds += perf_counter()-start
        self.count += result.size
        return selected


def _truth(w):
    return scene.response(w, np.broadcast_to(sm.GRID, (len(w['bg']), 33)))


def _sources(base, n, planner, guard):
    w = scene.worlds(base, n, source=True)
    dark = scene.shutter(w, base, 4100)
    start = perf_counter()
    bot = sm.Scientist(n)
    fit = perf_counter()-start
    for t in range(6):
        guard()
        idx = planner.probe(bot)
        pictures = scene.record(w, plan.ACTIONS[idx], base, 4110+t)
        start = perf_counter()
        bot.update(idx, sm.observe(dark, pictures))
        fit += perf_counter()-start
    # Reserve an independent sequence for the gate. Exclude exact and
    # sign-reversed copies of trajectories that have already been observed.
    audit = _heldout([bot.trials], n, base, 4120, 1)[:, 0]
    pictures = scene.record(w, plan.ACTIONS[audit], base, 4121)
    start = perf_counter()
    reading = sm.observe(dark, pictures)
    ops, raw = sm.invent(bot.curve, np.stack(bot.trials, 1), (audit, reading),
                         np.stack(bot.readings, 1))
    curves = [sm.evaluate(op) for op in ops]
    fit += perf_counter()-start
    # Nothing below this point affects either admission or the learned curves.
    found = np.asarray(curves).reshape(-1, 33)
    extra = _truth(w)-sm.GRID
    normalized = extra/np.linalg.norm(extra, axis=1, keepdims=True)
    match = abs(normalized @ found.T)/np.maximum(1e-9, np.linalg.norm(found, axis=1))
    covered = (match >= .98).any(axis=1)
    predicted = (sm.DESIGN[audit] @ bot.curve[..., None])[:, -1, 0]
    actual = scene.motion(w, plan.ACTIONS[audit])[:, -1]
    counts = dict(two=_count([len(ops) == 2]), both_shapes=_count([covered.all()]),
                  covered=_count(covered), check=_count(abs(predicted-actual) <= .10))
    return ops, curves, raw, counts, fit


def _heldout(histories, n, base, part, size):
    # Same evaluation set for every arm, selected after freezing all models.
    choices = np.vstack(histories).T
    rank = env.stream(base, part).random((n, 625))
    for x in (choices, 624-choices):
        rank[np.arange(n)[:, None], x] = np.inf
    return rank.argsort(axis=1)[:, :size]


def _run(base, n, name, w, dark, operators, planner, guard, trace):
    start = perf_counter()
    bot = sm.Scientist(n, operators)
    fit = perf_counter()-start
    history = []
    for t in range(STEPS):
        guard()
        if name == 'random':
            idx = env.stream(base, 4220+t).integers(625, size=n)
        elif name == 'fixed':
            idx = np.full(n, FIXED[t], int)
        else:
            idx = planner.probe(bot, spread=name == 'spread')
        if trace is not None:
            before = bot.curve.copy()
            rivals = np.stack((before, bot.committee[:, 0], bot.committee[:, 1]), 1)
            predictions = rivals @ sm.DESIGN[idx].transpose(0, 2, 1)
        pictures = scene.record(w, plan.ACTIONS[idx], base, 4210+t)
        start = perf_counter()
        measured = sm.observe(dark, pictures)
        bot.update(idx, measured)
        fit += perf_counter()-start
        history.append((bot.curve.copy(), bot.winner.copy()))
        if trace is not None:
            for j, choice in enumerate(idx):
                trace[j]['probes'].append(dict(
                    actions=((plan.ACTIONS[choice]-2)/2).tolist(),
                    signal=(plan.SIGNAL[choice]/32).tolist(),
                    predictions=predictions[j].tolist(), observed=measured[j].tolist(),
                    before=before[j].tolist(), after=bot.curve[j].tolist(),
                    winner=bot.names[bot.winner[j]]))
    return history, bot, fit


def _goal_score(w, curves, targets, planner):
    n = len(curves)
    choice = planner.goal(np.repeat(curves, GOALS, axis=0), targets.ravel())
    actual = scene.motion(w, plan.ACTIONS[choice.reshape(n, GOALS)])[:, :, -1]
    return _count(abs(actual-targets) <= .10)


def _score(w, history, bot, test, endpoints, targets, planner, trace):
    n = len(test)
    groups = w['kind']
    scores, hits, precise = {}, [], []
    for t, (curves, _) in enumerate(history, 1):
        pred = (sm.DESIGN[test, -1] @ curves[..., None])[..., 0]
        good = abs(pred-endpoints) <= .10
        hits.append(good)
        precise.append(abs(pred-endpoints) <= .025)
        scores['after'+str(t)] = _count(good)
        if trace is not None:
            for j, h in enumerate(good.sum(1)):
                trace[j]['probes'][t-1]['hits'] = int(h)
    curves, winner = history[1]
    for j, kind in enumerate(scene.KINDS):
        scores[kind+'2'] = _count(hits[1][groups == j])
    scores['late_mix'] = _count(hits[-1][groups == 1])
    scores['early'] = _count(np.stack(hits[:2])[:, groups <= 1])
    scores['early_precise'] = _count(np.stack(precise[:2])[:, groups <= 1])
    scores['mix_precise'] = _count(precise[1][groups == 1])
    scores['reject_linear'] = _count(winner[groups != 3] != 0)
    truth = _truth(w)[:, 1:31]
    for t in (2, 4):
        rms = np.mean((history[t-1][0][:, 1:31]-truth)**2, axis=1)**.5
        scores['recovered'+str(t)] = _count(rms <= .05)
    selected = np.array([bot.names[j].count('G') for j in winner])
    scores['single_use'] = _count(selected[groups == 0] == 1)
    scores['mix_use'] = _count(selected[groups == 1] == 2)
    scores['alien_reject'] = _count(selected[groups == 2] == 0)
    scores['null_reject'] = _count(winner[groups == 3] == 0)
    scores['goals'] = _goal_score(w, curves, targets, planner)
    return scores


def _same_data(w, bot, test, endpoints):
    """A fresh no-library model sees the very same two active probes."""
    cold = sm.Scientist(len(test))
    counts = []
    for i in range(2):
        cold.update(bot.trials[i], bot.readings[i])
        pred = (sm.DESIGN[test, -1] @ cold.curve[..., None])[..., 0]
        counts.append(abs(pred-endpoints) <= .025)
    return _count(np.stack(counts)[:, w['kind'] <= 1])


def block(study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    if study != '024':
        raise ValueError('Expected study 024')
    guard()
    start = perf_counter()
    core = fixture(base, n, torch, verify)
    planner = Planner(torch, verify)
    ops, curves, raw, source, fit = _sources(base, n, planner, guard)
    # Targets are generated only after the library is frozen.
    w = scene.worlds(base, n)
    dark = scene.shutter(w, base, 4200)
    runs = {}
    if trace is not None:
        trace.update(operators=[dict(op, curve=g.tolist()) for op, g in zip(ops, curves)],
                     worlds=[dict(kind=scene.KINDS[j], truth=h.tolist(), probes=[])
                             for j, h in zip(w['kind'], _truth(w))])
    for name in ARMS:
        memory = [] if name == 'cold' else raw if name == 'raw' else curves
        rows = trace['worlds'] if trace is not None and name == 'active' else None
        history, bot, seconds = _run(base, n, name, w, dark, memory, planner, guard, rows)
        runs[name] = history, bot
        fit += seconds
    guard()
    test = _heldout([bot.trials for _, bot in runs.values()], n, base, 4300, TEST)
    endpoints = scene.motion(w, plan.ACTIONS[test])[..., -1]
    targets = env.stream(base, 4301).uniform(-2.5, 2.5, (n, GOALS))
    totals = {k: {} for k in METRICS}
    totals['source'] = source
    for name, (history, bot) in runs.items():
        guard()
        rows = trace['worlds'] if trace is not None and name == 'active' else None
        scores = _score(w, history, bot, test, endpoints, targets, planner, rows)
        for k, v in scores.items():
            totals[k][name] = v
    tick = perf_counter()
    totals['same_data'] = dict(active=totals['early_precise']['active'].copy(),
                               no_library=_same_data(w, runs['active'][1], test, endpoints))
    fit += perf_counter()-tick
    count = planner.count+core['count']
    if count != comparisons(study)*n:
        raise ValueError('Incomplete search')
    model = dict(format='scientist-v1', operators=ops, example=runs['active'][1].export(0))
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
