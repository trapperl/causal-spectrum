"""012. Learn and control continuous motion from 32x32 grayscale movies."""
from collections import Counter
from hashlib import sha256
import math
from time import perf_counter

import numpy as np

import glide_model as gm
import glide_plan as plan
import glide_scene as env
import glide_vision as vision
from night_experiment import _merge, fingerprint


DISCOVERY, PROBES, CHANGE_STEPS, FLIGHT = 192, 12, 48, 32
DROPS = (5, 6, 7, 19, 20, 21, 26, 27)
FORECAST = ('adaptive', 'linear', 'harmonic', 'memoryless', 'ballistic')
CONTROLLERS = (('stable', 'adaptive'), ('stable', 'stale'),
               ('shift', 'adaptive'), ('shift', 'frozen'),
               ('stable', 'greedy'), ('shift', 'greedy'))
N_MPC = 4
COMPARISONS = (1+N_MPC*FLIGHT)*len(plan.CANDIDATES)
GROUPS = dict(localization=('fitted', 'raw', 'dim', 'raw_dim', 'reject_blank'),
              camera=('fitted', 'shifted'), tight16=FORECAST,
              mechanism=('correct', 'with_field', 'without_field'),
              **{f'forecast{t}': FORECAST for t in (1, 4, 8, 16)},
              repair=('adaptive', 'frozen'), stationary=('adaptive', 'frozen'),
              reflection=('adaptive', 'frozen'),
              detection=('within6', 'within12', 'stable_alarm', 'premature'),
              stable=('adaptive', 'greedy', 'stale'), shift=('adaptive', 'greedy', 'frozen'),
              stable_tight=('adaptive', 'greedy', 'stale'), shift_tight=('adaptive', 'greedy', 'frozen'),
              stable_end=('adaptive', 'greedy', 'stale'), shift_end=('adaptive', 'greedy', 'frozen'),
              stable_gap=('adaptive', 'greedy', 'stale'), shift_gap=('adaptive', 'greedy', 'frozen'),
              flight_alarm=('stable', 'shift'))
COLUMNS = [g+'/'+m for g, methods in GROUPS.items() for m in methods]
CONTRASTS = dict(camera=[('fitted', 'shifted')], localization=[('fitted', 'raw'), ('dim', 'raw_dim')],
                 **{g: [('adaptive', arm) for arm in methods if arm != 'adaptive']
                    for g, methods in GROUPS.items() if 'adaptive' in methods})


def _count(values):
    a = np.asarray(values, bool)
    return dict(correct=int(a.sum()), n=int(a.size))


def _distance(a, b):
    return np.linalg.norm(gm.wrap(a-b), axis=-1)


def _tile(items, n):
    return {k: np.repeat(a, n, axis=0) for k, a in items.items()}


def fixture(base, n, torch=None, verify=False):
    """Platform-independent fixture, isolated from fitted floating-point values."""
    rng = env.stream(base, 1)
    weights = rng.integers(-2500, 2501, (n, 9, 2))/4096.
    pos = rng.integers(8192, size=(n, 2))/256.
    vel = rng.integers(-800, 801, size=(n, 2))/256.
    goals = rng.integers(8192, size=(n, 2))/256.
    costs = plan.costs(weights, pos, vel, goals, torch, verify)
    return dict(base=base, worlds=n, count=int(costs.size),
                digest=sha256(np.asarray(costs, '<i8').tobytes()).hexdigest())


def discover(base, before, bg, times, guard, trace=None):
    n = len(bg)
    actions = env.stream(base, 2).integers(5, size=(n, DISCOVERY))
    x = env.movie(before, env.start(base, n, 3), actions)
    frames = vision.render(bg, x, env.stream(base, 4))
    if trace is not None:
        trace.update(discovery=frames[0].copy(), actions=actions[0].copy())
    guard()
    start = perf_counter()
    detector = vision.fit(frames)
    xy, seen = vision.encode(detector, frames)
    times['fit_vision'] = perf_counter()-start
    guard()
    start = perf_counter()
    motion = gm.fit_motion(xy, seen, actions)
    times['fit_motion'] = perf_counter()-start
    return dict(detector=detector, **motion)


def _test_flights(base, before, bg, model, guard):
    """Independent starts, two observed frames, then sixteen action-only steps."""
    n = len(bg)
    commands = env.stream(base, 5).integers(5, size=(n*PROBES, 17))
    true = env.movie(_tile(before, PROBES), env.start(base, n*PROBES, 6), commands)
    true = true.reshape(n, PROBES, 18, 2)
    flat = true.reshape(n, -1, 2)
    totals, loc = {}, {}
    for gain, name, raw in [(1., 'fitted', 'raw'), (.35, 'dim', 'raw_dim'), (0., None, None)]:
        guard()
        frames = vision.render(bg, flat, env.stream(base, 7), gain)
        xy, seen = vision.encode(model['detector'], frames)
        if not gain:
            loc['reject_blank'] = _count(~seen)
            continue
        loc[name] = _count(seen & (_distance(xy, flat) <= .5))
        loc[raw] = _count(_distance(vision.raw(frames), flat) <= .5)
        if gain == 1.:
            # No post-warmup readings enter any autonomous forecast.
            p = xy.reshape(n, PROBES, 18, 2)[:, :, :2].copy()
            valid = seen.reshape(n, PROBES, 18)[:, :, :2].all(axis=2)
    totals['localization'] = loc
    # Same path and sensor noise, static scenery misregistered by five pixels.
    changed = vision.render(np.roll(bg, 5, axis=2), flat, env.stream(base, 7))
    other, ok = vision.encode(model['detector'], changed)
    totals['camera'] = dict(fitted=loc['fitted'], shifted=_count(ok & (_distance(other, flat) <= .5)))
    actions = commands.reshape(n, PROBES, 17)
    for method in FORECAST:
        pos, vel = p[:, :, 1], gm.wrap(p[:, :, 1]-p[:, :, 0])
        for t in range(1, 17):
            if method == 'ballistic':
                pos = (pos+vel) % 32
            else:
                w = model['weights' if method == 'adaptive' else method]
                pos, vel = gm.move(w, pos, vel, actions[:, :, t])
            if t in (1, 4, 8, 16):
                good = valid & (_distance(pos, true[:, :, t+1]) <= 1.)
                totals.setdefault(f'forecast{t}', {})[method] = _count(good)
                if t == 16:
                    totals.setdefault('tight16', {})[method] = _count(
                        valid & (_distance(pos, true[:, :, -1]) <= .1))
    return totals


def _surprise(base, before, after, bg, model, guard):
    """Paired passive interventions. The evaluator owns the switch times."""
    n = len(bg)
    commands = env.stream(base, 8).integers(5, size=(n, CHANGE_STEPS))
    start = env.start(base, n, 9)
    switch = env.stream(base, 10).integers(12, 24, size=n)
    totals = {}
    reflected = dict(before, motor=before['motor'].copy())
    reflected['motor'][:, 0] *= -1.
    for name, final in [('stationary', before), ('repair', after), ('reflection', reflected)]:
        guard()
        truth = env.movie(before, start, commands, final, switch)
        frames = vision.render(bg, truth, env.stream(base, 11))
        xy, seen = vision.encode(model['detector'], frames)
        totals[name] = {}
        for method in ('adaptive', 'frozen'):
            state = gm.initialize(model['weights'], xy[:, :2], seen[:, :2])
            first = np.full(n, 999)
            hits = []
            for t in range(1, CHANGE_STEPS):
                a = commands[:, t]
                pred, _ = gm.move(state['weights'], state['pos'], state['vel'], a)
                if t >= CHANGE_STEPS-16:
                    hits.append(_distance(pred, truth[:, t+1]) <= .25)
                gm.observe(state, a, xy[:, t+1], seen[:, t+1], adapt=(method == 'adaptive'))
                first = np.where(state['changes'] > 0, np.minimum(first, t), first)
            totals[name][method] = _count(hits)
            if method == 'adaptive':
                if name == 'stationary':
                    stable = _count(first < 999)
                elif name == 'repair':
                    delay = first-switch+1
                    totals['detection'] = dict(within6=_count((delay >= 1) & (delay <= 6)),
                        within12=_count((delay >= 1) & (delay <= 12)), stable_alarm=stable,
                        premature=_count(delay < 1))
    return totals


def control(base, before, after, bg, model, times, torch=None, verify=False,
            guard=lambda: None, trace=None):
    """Same initial movie, rendered goal and noise for all six online policies."""
    n = len(bg)
    first = env.start(base, n, 12)
    warm = env.movie(before, first, np.zeros((n, 1), np.int64))
    target = (warm[:, 1]+env.stream(base, 13).uniform(7., 15., (n, 2)) *
              env.stream(base, 14).choice([-1., 1.], size=(n, 2))) % 32
    pictures = vision.render(bg, np.concatenate((warm, target[:, None]), axis=1),
                             env.stream(base, 15))
    xy, seen = vision.encode(model['detector'], pictures)
    goal = xy[:, 2]
    valid = seen.all(axis=1)
    switch = env.stream(base, 16).integers(8, 16, size=n)
    if trace is not None:
        trace.update(goal=target[0].copy(), change=int(switch[0]),
                     runs={m: [] for g, m in CONTROLLERS if g == 'shift'})
    states = [gm.initialize(model['weights'], xy[:, :2], seen[:, :2]) for _ in CONTROLLERS]
    positions = [(warm[:, 1], gm.wrap(warm[:, 1]-warm[:, 0])) for _ in CONTROLLERS]
    errors = np.empty((len(CONTROLLERS), n, FLIGHT))
    gaps = np.zeros_like(errors)
    at_goal = np.tile(goal, (N_MPC, 1))
    count, plan_seconds = 0, 0.
    for t in range(FLIGHT):
        guard()
        tick = perf_counter()
        inputs = [np.concatenate([s[k] for s in states[:N_MPC]]) for k in ('weights', 'pos', 'vel')]
        costs = plan.costs(*inputs, at_goal, torch, verify)
        count += costs.size
        commands = list(np.split(plan.CANDIDATES[costs.argmin(axis=1), 0], N_MPC))
        plan_seconds += perf_counter()-tick
        for s in states[N_MPC:]:
            commands.append(plan.greedy(s['weights'], s['pos'], s['vel'], goal))
        switched = dict(before, motor=np.where((t >= switch)[:, None, None],
                                                after['motor'], before['motor']))
        for i, ((group, method), state, a) in enumerate(zip(CONTROLLERS, states, commands)):
            dynamics = before if group == 'stable' else switched
            positions[i] = env.step(dynamics, *positions[i], a)
            actual = positions[i][0]
            image = vision.render(bg, actual[:, None], env.stream(base, 100+t),
                                  0. if t in DROPS else 1.)
            obs, ok = vision.encode(model['detector'], image)
            gm.observe(state, a, obs[:, 0], ok[:, 0],
                       adapt=(method != 'frozen'), coast=(method != 'stale'))
            errors[i, :, t] = _distance(actual, target)
            gaps[i, :, t] = _distance(state['pos'], actual)
            if trace is not None and group == 'shift':
                trace['runs'][method].append(dict(image=image[0, 0].copy(), command=int(a[0]),
                    truth=actual[0].tolist(), estimate=state['pos'][0].tolist(),
                    distance=float(errors[i, 0, t]), seen=bool(ok[0, 0]),
                    changes=int(state['changes'][0])))
    totals = dict(flight_alarm={})
    for i, (g, method) in enumerate(CONTROLLERS):
        totals.setdefault(g, {})[method] = _count((errors[i, :, -8:] <= 1.) & valid[:, None])
        totals.setdefault(g+'_tight', {})[method] = _count((errors[i, :, -8:] <= .5) & valid[:, None])
        totals.setdefault(g+'_end', {})[method] = _count((errors[i, :, -1] <= 1.) & valid)
        totals.setdefault(g+'_gap', {})[method] = _count((gaps[i][:, DROPS] <= 1.) & valid[:, None])
        if method == 'adaptive':
            totals['flight_alarm'][g] = _count(states[i]['changes'] > 0)
    times['planning'] = plan_seconds
    return totals, int(count)


def block(base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    guard()
    core = fixture(base, n, torch, verify)
    before, after, field = env.machines(base, n)
    bg = vision.scene(base, n)
    times = {}
    model = discover(base, before, bg, times, guard, trace)
    first = gm.export(model)
    guard()
    start = perf_counter()
    totals = _test_flights(base, before, bg, model, guard)
    totals['mechanism'] = dict(correct=_count(model['spatial'] == field),
                              with_field=_count(model['spatial'][field]),
                              without_field=_count(~model['spatial'][~field]))
    times['forecast'] = perf_counter()-start
    start = perf_counter()
    totals.update(_surprise(base, before, after, bg, model, guard))
    times['repair'] = perf_counter()-start
    start = perf_counter()
    feedback, count = control(base, before, after, bg, model, times, torch, verify, guard, trace)
    times['control_other'] = perf_counter()-start-times['planning']
    totals.update(feedback)
    count += core['count']
    if count != n*COMPARISONS or set(totals) != set(GROUPS) or any(
            set(totals[g]) != set(methods) for g, methods in GROUPS.items()):
        raise ValueError('Missing scores or planner outputs')
    scores = [totals[g][m]['correct'] for g, methods in GROUPS.items() for m in methods]
    return dict(base=base, per_condition=n, comparisons=count, model=first, scores=scores,
                totals=totals, core=core), times


def blank():
    return dict(completed=0, signatures=[], scores=[], totals={}, paired={})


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


def _paired(row):
    blocks, n = row['blocks'], row['n']
    se = math.sqrt((blocks*row['squares']-row['gain']**2)/(blocks-1))/n if blocks > 1 else None
    return dict(gain=round(row['gain']/n, 8), se=None if se is None else round(se, 8),
                wins=row['wins'], ties=row['ties'], blocks=blocks)


def summarize(progress):
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                block_digests=progress['signatures'], score_columns=COLUMNS,
                block_scores=progress['scores'], totals=progress['totals'],
                rates={g: {m: round(t['correct']/t['n'], 8) for m, t in arms.items()}
                       for g, arms in progress['totals'].items()},
                paired={name: _paired(row) for name, row in progress['paired'].items()})
