"""025. Does an evolving formula library change the rate of learning?"""
from collections import Counter
from time import perf_counter

import numpy as np

import scientist_experiment as study24
import scientist_model as sm
import scientist_plan as plan
import cumulative_memory as memory
import cumulative_scene as scene
from glide_experiment import blank, fixture, fingerprint, _count, _merge, _paired


ARMS = ('live', 'cold', 'frozen', 'recent', 'raw')
PHASES = ('First family', 'Second family', 'Third family', 'Fourth family',
          'Changed response', 'Fifth family', 'Sixth family', 'First family returns')
CHECKS = ('panel', 'mix', 'saved', 'original', 'unknown')
GROUPS = {k+str(i): ARMS for k in CHECKS for i in range(9)}
GROUPS.update({f'composition{i}': ('live', 'singles') for i in range(9)})
GROUPS.update({f'pair_use{i}': ('live',) for i in range(9)})
GROUPS.update({f'stream{i+1}': ARMS for i in range(8)})
GROUPS.update(late=ARMS, returned=ARMS, recovery=ARMS,
              **{k: ('end', 'start') for k in
                 ('growth', 'speedup', 'acceleration', 'persistence', 'loss', 'relearning')},
              events=('add', 'revise', 'retain', 'skip', 'evict'),
              lifecycle=('first_four', 'changed', 'replaced', 'returned'))
COLUMNS = [k+'/'+a for k, names in GROUPS.items() for a in names]
CONTRASTS = {k: [(names[0], a) for a in names[1:]] for k, names in GROUPS.items()
             if k not in ('events', 'lifecycle')}


def columns(study):
    return COLUMNS


def contrasts(study):
    return CONTRASTS


def comparisons(study):
    return 625*5


def _matched_paths(w, base, histories, part):
    n = len(w['kind'])
    path = study24._heldout([histories], n, base, part, 64)
    endpoints = scene.motion(w, plan.ACTIONS[path])[..., -1]
    return sm.DESIGN[path, -1], endpoints


def _discovery(base, w, planner, guard):
    """Batched data acquisition only. Each scientist starts with an empty prior.

    No family label, future library state, exam answer or other world's data
    influence which experiment a scientist requests. All arms see the same
    camera record. Library updates take place serially, in _course.
    """
    n = len(w['kind'])
    dark = scene.shutter(w, base, 5100)
    bot = sm.Scientist(n)
    seconds = 0.
    for t in range(4):
        guard()
        idx = planner.probe(bot)
        frames = scene.record(w, plan.ACTIONS[idx], base, 5101+t)
        start = perf_counter()
        bot.update(idx, sm.observe(dark, frames))
        seconds += perf_counter()-start
    audit = study24._heldout([bot.trials], n, base, 5105, 1)[:, 0]
    frames = scene.record(w, plan.ACTIONS[audit], base, 5106)
    observed = sm.observe(dark, frames)
    panel = _matched_paths(w, base, bot.trials+[audit], 5107)
    return (np.stack(bot.trials, 1), np.stack(bot.readings, 1), bot.curve,
            audit, observed, panel, seconds)


def _exam(base):
    """This exact camera record and exam are reused at each checkpoint."""
    w = scene.worlds(base, 32, panel=True)
    dark = scene.shutter(w, base, 5200)
    ids, readings = [], []
    for j, choice in enumerate(study24.FIXED):
        ids.append(np.full(32, choice, int))
        frames = scene.record(w, plan.ACTIONS[ids[-1]], base, 5201+j)
        readings.append(sm.observe(dark, frames))
    return np.asarray(study24.FIXED), np.stack(readings, 1), _matched_paths(w, base, ids, 5206)


def _arms(lib, frozen):
    live = lib.snapshot()
    return dict(live=live, cold=(), frozen=live if frozen is None else frozen,
                recent=lib.snapshot(recent=True), raw=lib.snapshot(raw=True))


def _evaluate(arms, trials, readings, panel, steps):
    """All arms get exactly the same trials. Results go only to the scorer."""
    design, truth = panel
    cache, errors = {}, {}
    for name, bank in arms.items():
        key = tuple(map(id, bank))
        if key not in cache:
            predictions = [memory.predict(bank, trials[:k], readings[:, :k])[0]
                           for k in range(1, steps+1)]
            forecast = np.einsum('ntj,snj->snt', design, np.stack(predictions))
            cache[key] = abs(forecast-truth)
        errors[name] = cache[key]
    return errors


def _checkpoint(arms, exam):
    result = {k: {} for k in CHECKS}
    for name, d in _evaluate(arms, *exam, 4).items():
        strict = d[:2] <= .025
        result['panel'][name] = strict[:, :28]
        result['mix'][name] = strict[:, 16:28]
        result['original'][name] = strict[:, :4]
        result['unknown'][name] = strict[:, 28:]
        # If threshold is first met on probe p, credit 5-p saved probes.
        # A miss gets zero. All four probes are actually collected.
        ready = (d[:, :28] <= .05).sum(axis=-1) >= 58
        result['saved'][name] = np.maximum.accumulate(ready, axis=0)
    # Remove just the two-operator hypotheses, holding membership fixed.
    trials, readings, (design, truth) = exam
    rows = slice(16, 28)
    bank = arms['live']
    singles = []
    for k in (1, 2):
        est, _ = memory.predict(bank, trials[:k], readings[rows, :k], pairs=False)
        pred = np.einsum('ntj,nj->nt', design[rows], est)
        singles.append(abs(pred-truth[rows]) <= .025)
    result['composition'] = dict(live=result['mix']['live'], singles=np.stack(singles))
    _, names = memory.predict(bank, trials[:2], readings[rows, :2])
    result['pair_use'] = dict(live=np.array([' + ' in name for name in names]))
    return result


def _course(base, w, data, exam, guard, trace):
    idx, readings, estimates, audit, observed, panel, _ = data
    n = len(idx)
    width = n//8
    lib = memory.Library()
    frozen = None
    checkpoints = [_checkpoint(_arms(lib, None), exam)]
    log = {a: np.zeros((n, 2, 64), bool) for a in ARMS}
    events = []
    for i in range(n):
        if i % 8 == 0:
            guard()
        # Score on the incoming world before admitting ANY update from it.
        arms = _arms(lib, frozen)
        holdout = tuple(x[i:i+1] for x in panel)
        errors = _evaluate(arms, idx[i], readings[i:i+1], holdout, 2)
        for name, e in errors.items():
            log[name][i] = e[:, 0] <= .025
        event = lib.update(estimates[i], idx[i], readings[i], audit[i], observed[i])
        events.append(event['action'])
        if trace is not None:
            trace.setdefault('events', []).append(dict(event,
                phase=PHASES[w['phase'][i]], kind=str(w['kind'][i]),
                hits={a: int(v[i].sum()) for a, v in log.items()}))
        if i+1 == n//2:
            frozen = lib.snapshot()
        if (i+1) % width == 0:
            checkpoints.append(_checkpoint(_arms(lib, frozen), exam))
    totals = {}
    for i, checkpoint in enumerate(checkpoints):
        for key, methods in checkpoint.items():
            totals[key+str(i)] = {a: _count(row) for a, row in methods.items()}
    for i in range(8):
        totals['stream'+str(i+1)] = {a: _count(row[width*i:width*(i+1)])
                                    for a, row in log.items()}
    for key, sl in [('late', slice(n//2, None)), ('returned', slice(n-width, n-width+2)),
                    ('recovery', slice(-max(1, width//2), None))]:
        totals[key] = {a: _count(row[sl]) for a, row in log.items()}

    def curve(j, k='panel'):
        return checkpoints[j][k]['live']

    for key, end, start in [('growth', curve(4), curve(0)),
                            ('speedup', curve(4, 'saved'), curve(0, 'saved')),
                            ('persistence', curve(8), curve(0)),
                            ('loss', curve(7, 'original'), curve(4, 'original')),
                            ('relearning', curve(8, 'original'), curve(7, 'original')),
                            # Half the second difference. The sign tests acceleration.
                            ('acceleration', np.stack([curve(4), curve(0)]),
                             np.stack([curve(2), curve(2)]))]:
        totals[key] = dict(end=_count(end), start=_count(start))
    totals['events'] = {a: _count(np.asarray(events) == a) for a in GROUPS['events']}
    totals['lifecycle'] = dict(
        first_four=_count([events[:4*width].count('add') == 4]),
        changed=_count(['revise' in events[4*width:5*width]]),
        replaced=_count(['evict' in events[5*width:7*width]]),
        returned=_count(['evict' in events[7*width:]]))
    return totals, lib.export()


def block(study, base, n, torch=None, verify=False, guard=lambda: None, *, trace=None):
    if study != '025' or n < 16 or n % 8:
        raise ValueError('Expected eight phases of curriculum 025')
    guard()
    start = perf_counter()
    core = fixture(base, n, torch, verify)
    planner = study24.Planner(torch, verify)
    w = scene.worlds(base, n)
    data = _discovery(base, w, planner, guard)
    exam = _exam(base)
    tick = perf_counter()
    totals, model = _course(base, w, data, exam, guard, trace)
    fit = perf_counter()-tick+data[-1]
    count = core['count']+planner.count
    if (count != comparisons(study)*n or totals.keys() != GROUPS.keys()
            or any(set(totals[g]) != set(arms) for g, arms in GROUPS.items())):
        raise ValueError('Incomplete computation')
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
