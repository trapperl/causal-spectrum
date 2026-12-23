"""014–018. Score matched policies on uninterrupted, costed visual missions."""
from collections import Counter
from time import perf_counter

import numpy as np

from glide_experiment import _count, _distance, _merge, _paired, blank, discover, fingerprint, fixture
import glide_scene as env
from patrol_model import ARMS, Fleet
from patrol_memory import SLOTS
import patrol_scene as scene


T = scene.LENGTH
COMPARISONS = (1+len(ARMS)*T)*625
METRICS = ('occupancy', 'fine', 'changed', 'stable', 'reached', 'finish',
           'early', 'late', 'last_three', 'forecast', 'tracking', 'sampled',
           'free', 'last_free', 'alarm4', 'stable_alarm')
BANK = ('used', 'correct', 'learned', 'wrong', 'last_used', 'last_correct', 'last_wrong',
        'ever_wrong', 'ever_learned')
GROUPS = {k: ARMS for k in METRICS}
GROUPS['bank'] = BANK
COLUMNS = [k+'/'+a for k, arms in GROUPS.items() for a in arms]
PAIRS = (('adaptive', 'clock'), ('adaptive', 'full'), ('adaptive', 'passive'),
         ('adaptive', 'frozen'), ('memory', 'adaptive'), ('memory', 'passive'),
         ('memory', 'full'), ('memory', 'frozen'))
CONTRASTS = {k: PAIRS for k in ('occupancy', 'changed', 'stable', 'reached', 'late',
                                 'last_three', 'forecast', 'free', 'last_free')}


def _repeat(x):
    return np.concatenate([x]*len(ARMS))


def _windows(x, events):
    """One 14-step window starting at each physical switch in a changed world."""
    rows, t = np.nonzero(events)
    return x[rows[:, None], t[:, None]+np.arange(14)]


def _scores(w, log):
    changed = ~w['stable']
    totals = {k: {} for k in GROUPS}
    event = w['event']
    last = event & (event[:, ::-1].cumsum(1)[:, ::-1] <= 3)
    sampled = ~w['visible'].copy()
    if 'pose' not in w:
        sampled[changed, 15::16] = True
    for j, a in enumerate(ARMS):
        near = log['near'][j]
        windows = _windows(near, event)
        counts = dict(occupancy=near, fine=log['fine'][j], changed=near[changed],
                      stable=near[~changed], reached=near.reshape(len(near), 4, 32).any(2),
                      finish=near[:, 31::32], early=windows[:, :6], late=windows[:, 8:],
                      last_three=_windows(near, last), forecast=log['forecast'][j][changed],
                      tracking=log['tracking'][j][changed], sampled=log['tracking'][j][sampled],
                      free=~log['probe'][j][changed], last_free=~_windows(log['probe'][j], last),
                      alarm4=_windows(log['alarm'][j], event)[:, :4].any(1),
                      stable_alarm=log['alarm'][j][~changed].any(1))
        for k, v in counts.items():
            totals[k][a] = _count(v)
    for name in BANK:
        if name.startswith('ever_'):
            totals['bank'][name] = _count(log[name[5:]][changed].any(1))
            continue
        key = name.removeprefix('last_')
        totals['bank'][name] = _count(_windows(log[key], last if name.startswith('last_')
                                               else event).any(1))
    return totals


def _new_log(n):
    log = {k: np.zeros((len(ARMS), n, T), bool)
           for k in ('near', 'fine', 'probe', 'alarm', 'forecast', 'tracking')}
    for k in ('used', 'correct', 'learned', 'wrong'):
        log[k] = np.zeros((n, T), bool)
    return log


def _memory_audit(log, tags, w, t, info):
    # Tags are held by the evaluator alone. A fit made during a transition
    # carries its completion-time label, not a guarantee of accurate coefficients.
    n = len(tags)
    slot = info['recalled'][-n:]
    active = slot >= 0
    truth = w['regimes'][:, t]
    correct = active & (tags[np.arange(n), slot.clip(min=0)] == truth)
    log['used'][:, t] = active
    log['correct'][:, t] = correct
    log['learned'][:, t] = correct & (slot > 0) & (truth != 0)
    log['wrong'][:, t] = active & ~correct
    saved = info['saved'][-n:]
    rows = np.flatnonzero(saved >= 0)
    tags[rows, saved[rows]] = truth[rows]


def mission(w, prior, times, guard, torch=None, verify=False, trace=None):
    n = len(w['stable'])
    log = _new_log(n)
    tags = np.full((n, SLOTS), -1, int)
    tags[:, 0] = 0
    sample = int(np.flatnonzero(~w['stable'])[0])
    detectors = {k: _repeat(a) for k, a in prior['detector'].items()}
    fleet = Fleet(detectors, _repeat(prior['weights']), _repeat(w['warm']),
                  np.repeat(ARMS, n), moving_camera=('pose' in w))
    pos, vel = map(_repeat, w['start'])
    if trace is not None:
        trace.update(index=sample, events=np.flatnonzero(w['event'][sample]).tolist(),
                     goals=w['goals'][sample].tolist(), rows=[])
    vision = learning = planning = 0.
    count = 0
    for t in range(T):
        guard()
        if t % 32 == 0:
            fleet.set_goal(_repeat(w['goal_images'][:, t//32:t//32+1]))
        tick = perf_counter()
        a, probing = fleet.choose(torch, verify)
        planning += perf_counter()-tick
        count += len(a)*625
        physics = {k: _repeat(x) for k, x in scene.motion(w, t).items()}
        pos, vel = env.step(physics, pos, vel, a)
        images = np.concatenate([scene.render(w, t, p) for p in np.split(pos, len(ARMS))])
        tick = perf_counter()
        xy, seen, appearance = fleet.decode(images)
        vision += perf_counter()-tick
        tick = perf_counter()
        info = fleet.observe(a, xy[:, 0], seen[:, 0], appearance[:, 0])
        learning += perf_counter()-tick
        d = _distance(pos, _repeat(w['goals'][:, t//32]))
        pred = _distance(info['predicted'], pos)
        tracking = _distance(fleet.state['pos'], pos)
        for name, values in dict(near=d<=1., fine=d<=.5, probe=probing,
                                 alarm=info['alarm'], forecast=pred<=.25,
                                 tracking=tracking<=1.).items():
            log[name][:, :, t] = values.reshape(len(ARMS), n)
        _memory_audit(log, tags, w, t, info)
        if trace is not None:
            indices = sample + n*np.arange(len(ARMS))
            row = dict(regime=int(w['regimes'][sample, t]), visible=bool(w['visible'][sample,t]))
            for key, values in dict(action=a, probe=probing, alarm=info['alarm'],
                                    recall=info['recalled'], save=info['saved'],
                                    position=pos, estimate=fleet.state['pos'], distance=d,
                                    error=pred).items():
                row[key] = values[indices].tolist()
            trace['rows'].append(row)
    times.update(vision=vision, planning=planning, learning=learning)
    return _scores(w, log), fleet.export((len(ARMS)-1)*n+sample), count


def block(study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    guard()
    core = fixture(base, n, torch, verify)
    w = scene.world(study, base, n)
    times = {}
    prior = discover(base, w['old'], w['bg'], times, guard)
    start = perf_counter()
    totals, model, count = mission(w, prior, times, guard, torch, verify, trace)
    times['other'] = perf_counter()-start-sum(times[k] for k in ('vision','learning','planning'))
    count += core['count']
    if count != n*COMPARISONS or any(set(totals[k]) != set(arms) for k, arms in GROUPS.items()):
        raise ValueError('Missing score or planning query')
    scores = [totals[g][a]['correct'] for g, arms in GROUPS.items() for a in arms]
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
