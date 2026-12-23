"""013. Independently randomized fault sets, matched probes and blind trials."""
import base64
from collections import Counter
from time import perf_counter

import numpy as np

import diagnose_model as dm
import diagnose_scene as scene
import diagnose_vision as optics
import glide_model as gm
import glide_plan as plan
import glide_scene as env
import glide_vision as vision
from glide_experiment import (_count, _distance, _tile, _paired, blank, discover, fixture,
                              fingerprint, _merge)


PROBES = ('active', 'random', 'balanced')
ARMS = PROBES + ('reset', 'frozen', 'legacy')
FLIGHT, TRIALS = 32, 8
COMPARISONS = (1+len(ARMS)*FLIGHT)*len(plan.CANDIDATES)
NAMES = ('camera', 'appearance', 'motors', 'inertia', 'current')
# Balanced open-loop design: equal counts for each axis and polarity.
BALANCED = (1, 3, 2, 4, 1, 1, 3, 3, 2, 2, 4, 4, 3, 1, 4, 2)
GROUPS = dict(alarm=('within4', 'early', 'stable'), pose=('exact',),
              camera_loc=('active', 'frozen'), appearance_loc=('active', 'fixed'),
              **{g: ('continuity', 'registered', 'frozen')
                 for g in ('viewport', 'scenery', 'near_view', 'near_scenery')},
              detected=NAMES, preserved=NAMES, exact4=PROBES, exact8=PROBES, exact16=PROBES,
              mixed=PROBES, single=PROBES, unchanged=PROBES, motor_axes=PROBES,
              forecast1=ARMS, forecast8=ARMS, precise8=ARMS, forecast16=ARMS,
              reversal8=ARMS, solo_flip8=ARMS, motor_only8=ARMS, stable8=ARMS, flow8=ARMS,
              goal=ARMS, fine=ARMS, final=ARMS, mixed_goal=ARMS, stable_goal=ARMS)
COLUMNS = [g+'/'+a for g, arms in GROUPS.items() for a in arms]
CONTRASTS = {g: [('active', a) for a in arms if a != 'active']
             for g, arms in GROUPS.items() if 'active' in arms}
for _name in ('viewport', 'scenery', 'near_view', 'near_scenery'):
    CONTRASTS[_name] = [('continuity', a) for a in ('registered', 'frozen')]


def _frame(pixels, action, xy, **extras):
    """Display quantization happens after measurement. Keep only the first case."""
    image = np.rint(pixels[0]*255).astype(np.uint8)
    return dict(image=base64.b64encode(image.tobytes()).decode('ascii'),
                command=int(action[0]), xy=xy[0].tolist(), **extras)


def _monitor(w, model, movie, commands, totals):
    calibration = dm.monitor(model, movie, commands)
    alarm = calibration['alarm']
    positive = w['labels'].any(1)
    delay = alarm-1-w['switch']
    totals['alarm'] = dict(within4=_count(((delay >= 0) & (delay < 4))[positive]),
                           early=_count(((alarm > 0) & (delay < 0))[positive]),
                           stable=_count(alarm[~positive] > 0))
    totals['pose'] = dict(exact=_count((calibration['pose']==w['pose']).all(1)[w['labels'][:, 0]]))
    return calibration


def diagnose(base, w, model, guard, trace=None):
    n = len(w['bg'])
    totals = {g: {} for g in GROUPS}
    initial, commands, path, movie = scene.watch(base, w)
    cal = _monitor(w, model, movie, commands, totals)
    labels = w['labels']
    complexity = labels.sum(1)
    old = dict(detector=model['detector'], weights=model['weights'],
               pose=np.zeros((n, 3), int), appearance=np.zeros(n, bool))
    variants = {'frozen': old}
    first = movie[:, -2:]
    legacy = gm.initialize(model['weights'], *vision.encode(old['detector'], first))
    random = env.stream(base, 804).integers(5, size=(n, dm.BUDGET))
    if trace is not None:
        trace.update(truth=labels[0].tolist(), change=int(w['switch'][0])+1,
                     alarm=int(cal['alarm'][0]), probes={}, guesses={}, runs={},
                     watch=[_frame(movie[:, i+2], a, path[:, i+2])
                            for i, a in enumerate(commands.T)])
    for policy in PROBES:
        guard()
        agent = dm.Investigator(model, cal, first)
        state = initial
        if trace is not None:
            trace['probes'][policy] = []
        for i in range(dm.BUDGET):
            a = (agent.choose() if policy == 'active' else random[:, i] if policy == 'random'
                 else np.full(n, BALANCED[i]))
            state = env.step(w['new'], *state, a)
            images = optics.render(w['bg'], state[0][:, None], env.stream(base, 810+i),
                                   w['pose'], w['style'])
            agent.update(a, images)
            if policy == 'active':
                pos, seen = vision.encode(old['detector'], images)
                gm.observe(legacy, a, pos[:, 0], seen[:, 0])
            if i+1 in (4, 8, 16):
                totals['exact'+str(i+1)][policy] = _count((agent.guess()==labels).all(1))
            if trace is not None:
                trace['probes'][policy].append(_frame(
                    images[:, 0], a, state[0], guess=agent.guess()[0].tolist(),
                    runner=agent.guess(True)[0].tolist(), margin=float(agent.fit['margin'][0])))
        guess = agent.guess()
        if trace is not None:
            trace['guesses'][policy] = guess[0].tolist()
        for group, include in [('mixed', complexity >= 2), ('single', complexity == 1),
                               ('unchanged', complexity == 0)]:
            totals[group][policy] = _count((guess==labels).all(1)[include])
        totals['motor_axes'][policy] = _count((agent.fit['axes'][:, :2]==w['axes']).all(1)[labels[:, 2]])
        if policy == 'active':
            for k, name in enumerate(NAMES):
                changed = labels[:, k]
                totals['detected'][name] = _count(guess[changed, k])
                totals['preserved'][name] = _count(~guess[~changed, k])
            variants['reset'] = agent.repaired(reset=True)
            variants['legacy'] = dict(old, weights=legacy['weights'])
        variants[policy] = agent.repaired()
    return variants, totals


def forecast(base, w, models, totals, guard):
    """Fresh positions and impulses, no intermediate feedback on the rollouts."""
    n = len(w['bg'])
    length = 16
    actions = env.stream(base, 840).integers(5, size=(n*TRIALS, length+1))
    actions[:, 0] = 0
    path = env.movie(_tile(w['new'], TRIALS), env.start(base, n*TRIALS, 841), actions)
    warm = path[:, :2].reshape(n, 2*TRIALS, 2)
    images = optics.render(w['bg'], warm, env.stream(base, 842), w['pose'], w['style'])
    labels = w['labels']
    # Paired perturbations. Compare a true five-pixel camera translation
    # and a moving backdrop with a fixed camera, the original 012 stress.
    detector = models['frozen']['detector']
    pre, seen = vision.encode(detector, vision.render(w['bg'], warm, env.stream(base, 843)))
    prior = seen.reshape(n, TRIALS, 2).all(2)
    estimate, _ = gm.move(models['frozen']['weights'], pre[:, 1::2],
                          gm.wrap(pre[:, 1::2]-pre[:, 0::2]), actions[:, 1].reshape(n, TRIALS))
    actual = path[:, 2].reshape(n, TRIALS, 2)
    ref = vision.render(w['bg'], actual, env.stream(base, 844))
    for group, dx, dy, camera in [('viewport', 5, 0, True), ('scenery', 5, 0, False),
                                  ('near_view', 0, -1, True), ('near_scenery', 0, -1, False)]:
        view = (np.roll(ref, (dy, dx), axis=(2, 3)) if camera else vision.render(
            np.roll(w['bg'], (dy, dx), axis=(1, 2)), actual, env.stream(base, 844)))
        fit = optics.analyze(detector, view)
        # If spurious rotation wins, use registration alone and count the error.
        pose = np.where(fit['pose'][..., :1] == 0, fit['pose'], 0)
        choice = dm.resolve_translation(fit['xy'], pose, estimate)
        totals[group]['continuity'] = _count(prior & fit['seen'] & (_distance(choice, actual) <= .5))
        totals[group]['registered'] = _count(fit['seen'] & (_distance(fit['xy'], actual) <= .5))
        loc, ok = vision.encode(detector, view)
        totals[group]['frozen'] = _count(ok & (_distance(loc, actual) <= .5))
    fixed = dict(models['active'], appearance=np.zeros(n, bool))
    for method, m in [('active', models['active']), ('fixed', fixed), ('frozen', models['frozen'])]:
        xy, ok = dm.read_frames(m, images)
        d = _distance(xy, warm)
        if method != 'fixed':
            totals['camera_loc'][method] = _count((ok & (d <= .5))[labels[:, 0]])
        if method != 'frozen':
            totals['appearance_loc'][method] = _count((ok & (d <= .05))[labels[:, 1]])
    for arm in ARMS:
        guard()
        model = models[arm]
        x, seen = dm.read_frames(model, images)
        x = x.reshape(n*TRIALS, 2, 2)
        valid = seen.reshape(n, TRIALS, 2).all(-1)
        p, v = x[:, 1], gm.wrap(x[:, 1]-x[:, 0])
        weights = np.repeat(model['weights'], TRIALS, axis=0)
        for t in range(1, length+1):
            p, v = gm.move(weights, p, v, actions[:, t])
            if t in (1, 8, 16):
                d = _distance(p, path[:, t+1]).reshape(n, TRIALS)
                within = valid & (d <= 1.)
                totals['forecast'+str(t)][arm] = _count(within)
                if t == 8:
                    totals['precise8'][arm] = _count(valid & (d <= .25))
                    totals['reversal8'][arm] = _count(within[w['reversal']])
                    totals['solo_flip8'][arm] = _count(within[w['reversal'] & (labels.sum(1)==1)])
                    totals['motor_only8'][arm] = _count(within[labels[:, 2] & (labels.sum(1)==1)])
                    totals['stable8'][arm] = _count(within[~labels.any(1)])
                    totals['flow8'][arm] = _count(within[labels[:, 4]])


def start_flight(base, w):
    n = len(w['bg'])
    warm = env.movie(w['new'], env.start(base, n, 850), np.zeros((n, 1), int))
    state = (warm[:, 1], gm.wrap(warm[:, 1]-warm[:, 0]))
    goal = (warm[:, 1]+env.stream(base, 851).uniform(7., 15., (n, 2)) *
            env.stream(base, 852).choice([-1., 1.], size=(n, 2))) % 32
    images = optics.render(w['bg'], warm, env.stream(base, 853), w['pose'], w['style'])
    goal_image = vision.render(w['bg'], goal[:, None], env.stream(base, 854))
    return state, goal, images, goal_image


def control(base, w, models, totals, torch, verify, guard, trace=None):
    n = len(w['bg'])
    initial, goal, images, goal_image = start_flight(base, w)
    picture, ok = vision.encode(models['active']['detector'], goal_image)
    targets = np.tile(picture[:, 0], (len(ARMS), 1))
    if trace is not None:
        trace['goal'] = goal[0].tolist()
    valid, states, physical, errors = {}, {}, {}, {}
    for arm in ARMS:
        xy, seen = dm.read_frames(models[arm], images)
        valid[arm] = seen.all(1) & ok[:, 0]
        states[arm] = gm.initialize(models[arm]['weights'], xy, seen)
        physical[arm] = initial
        errors[arm] = np.empty((n, FLIGHT))
        if trace is not None:
            trace['runs'][arm] = []
    count, seconds = 0, 0.
    for t in range(FLIGHT):
        guard()
        tick = perf_counter()
        inputs = [np.concatenate([states[a][k] for a in ARMS]) for k in ('weights', 'pos', 'vel')]
        costs = plan.costs(*inputs, targets, torch, verify)
        count += costs.size
        commands = np.split(plan.CANDIDATES[costs.argmin(1), 0], len(ARMS))
        seconds += perf_counter()-tick
        for arm, a in zip(ARMS, commands):
            state = states[arm]
            physical[arm] = env.step(w['new'], *physical[arm], a)
            p = physical[arm][0]
            frames = optics.render(w['bg'], p[:, None], env.stream(base, 860+t),
                                   w['pose'], w['style'])
            xy, seen = dm.read_frames(models[arm], frames)
            gm.observe(state, a, xy[:, 0], seen[:, 0], adapt=False)
            errors[arm][:, t] = _distance(p, goal)
            if trace is not None:
                trace['runs'][arm].append(_frame(
                    frames[:, 0], a, p, estimate=state['pos'][0].tolist(),
                    distance=float(errors[arm][0, t])))
    for arm in ARMS:
        near = valid[arm][:, None] & (errors[arm][:, -8:] <= 1.)
        totals['goal'][arm] = _count(near)
        totals['fine'][arm] = _count(valid[arm][:, None] & (errors[arm][:, -8:] <= .5))
        totals['final'][arm] = _count(near[:, -1])
        totals['mixed_goal'][arm] = _count(near[w['labels'].sum(1) >= 2])
        totals['stable_goal'][arm] = _count(near[~w['labels'].any(1)])
    return count, seconds


def block(base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    guard()
    core = fixture(base, n, torch, verify)
    w = scene.world(base, n)
    times = {}
    model = discover(base, w['old'], w['bg'], times, guard)
    start = perf_counter()
    models, totals = diagnose(base, w, model, guard, trace)
    times['diagnosis'] = perf_counter()-start
    start = perf_counter()
    forecast(base, w, models, totals, guard)
    times['forecast'] = perf_counter()-start
    start = perf_counter()
    count, planning = control(base, w, models, totals, torch, verify, guard, trace)
    times['planning'] = planning
    times['control_other'] = perf_counter()-start-planning
    count += core['count']
    if (count != n*COMPARISONS or set(totals) != set(GROUPS) or any(
            set(totals[g]) != set(arms) for g, arms in GROUPS.items())):
        raise ValueError('Missing scores or planner outputs')
    scores = [totals[g][a]['correct'] for g, arms in GROUPS.items() for a in arms]
    return dict(base=base, per_condition=n, comparisons=count, model=dm.export(models['active']),
                scores=scores, totals=totals, core=core), times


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
