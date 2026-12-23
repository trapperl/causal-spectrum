"""Experiment 004. Decide when to buy independent evidence after memory search."""
from collections import Counter
import math
from time import perf_counter

import numpy as np

from night_experiment import FULL, SMALL, fingerprint, _merge, _pool, blank
from night_features import contexts, losses, replay
from night_policy import (DEFER, DEFER_COST, UNIT, SEARCH_COST, READ_COST,
                          learn, decide as primary_decide)
from night_world import make
from opinion_inputs import opinions, CHECKS
from opinion_policy import (BASE, OLD, INVERT, ABSTAIN, DEFAULT_PRICE, PRICES,
                            fit, decide, encode, penalties, select_fixed)

CHANNELS = ('independent', 'half', 'shared')
FAMILIES = ('valid', 'inverted', 'pair', 'exception', 'fault')


def review(w, seed, primary, training, torch=None, verify=False):
    """Freeze the 003 choice. Reread only queries available at its first stop."""
    prior, table, words = w['prior'], w['table'], w['words']
    x = contexts(words, table, prior, w['observed'][:, :96], torch, verify)
    d = primary_decide(primary, x['passive'], x['active'])
    action, probes = d['action'], d['probes']
    rows = np.arange(len(action))
    stop = probes//12 - 1
    hints = x['passive'][rows, stop]
    sensors = opinions(w, seed)
    states = {k: encode(action, hints, prior[:, :CHECKS], sensors[k]) for k in CHANNELS}
    # These training responses come from a separate noisy channel, even if
    # the main and verification sensors both inherit the same fault.
    panel = slice(96, 128) if training else slice(128, 192)
    y = sensors['feedback'] if training else w['clean'][:, panel]
    err = losses(x, words[panel], table[:, panel], prior[:, panel], y)
    chosen = err[rows, stop, np.minimum(action, 3)]
    raw = np.column_stack((chosen, err[:, 0, 0]))
    states.update(costs=penalties(action, raw, y.shape[1]), primary=action,
                  effort=probes*READ_COST + d['searches']*SEARCH_COST,
                  level=sensors['level'])
    return states, x['signature']


def train_policy(train, dev):
    models = {}
    for source in CHANNELS:
        for price in PRICES if source == 'independent' else (DEFAULT_PRICE,):
            model = fit(train[source], train['costs'], price)
            model['k'] = select_fixed(model['fixed'], dev[source], dev['costs'], price)
            models[source+str(price)] = model
    return models


def score(r, action, used, price):
    cost = r['costs'][np.arange(len(action)), action]
    answered = (action != ABSTAIN) & ((action != BASE) | (r['primary'] != DEFER))
    errors = np.where(answered, cost//(UNIT//64), 0)
    original = r['costs'][:, BASE]
    comparable = answered & (r['primary'] != DEFER)
    return dict(n=np.ones(len(action), dtype=np.int8), answered=answered, errors=errors,
                invalidated=(cost < original) & comparable,
                spoiled=(cost > original) & comparable,
                opened=used > 0, checks=used, retained=(action == BASE) & answered,
                keep=action == OLD, inverse=action == INVERT, defer=~answered,
                effort=r['effort'], loss=cost + r['effort'] + used.astype(np.int32)*price,
                **{'stop_'+str(t): used == t for t in range(CHECKS+1)})


def evaluate(r, w, models, standard):
    results = {}
    n = len(r['primary'])
    for group, channel, price in [('standard' if standard else 'stress', 'independent', DEFAULT_PRICE),
                                 *([('half', 'half', DEFAULT_PRICE), ('shared', 'shared', DEFAULT_PRICE),
                                    ('cheap', 'independent', 4), ('expensive', 'independent', 64)]
                                   if standard else [])]:
        states = r[channel]
        m = models['independent'+str(price)]
        methods = dict(adaptive=decide(m['adaptive'], states),
                       fixed=decide(m['fixed'], states, m['k']),
                       never=decide(m['fixed'], states, 0),
                       always=decide(m['fixed'], states, CHECKS),
                       original=(np.zeros(n, np.int8), np.zeros(n, np.int8)))
        if channel != 'independent':
            methods['matched_training'] = decide(models[channel+str(price)]['adaptive'], states)
        groups = {group: slice(None)}
        if group in ('standard', 'stress', 'half', 'shared'):
            for i, family in enumerate(FAMILIES):
                label = 'random' if i == 4 and not standard else family
                groups[group+'/'+label] = w['family'] == i
        if group == 'standard':
            for level in (10, 20, 30):
                groups[group+'/noise_'+str(level)] = r['level'] == level
        for method, (a, k) in methods.items():
            if channel == 'shared':
                ids = np.flatnonzero(w['twin'] >= 0)
                for v in (a, k, r['primary']):
                    if not np.array_equal(v[ids], v[w['twin'][ids]]):
                        raise AssertionError('Shared-fault twins distinguishable')
            metrics = score(r, a, k, price)
            for name, mask in groups.items():
                results.setdefault(name, {})[method] = {key: int(v[mask].sum())
                                                        for key, v in metrics.items()}
    return results


def block(base, n, layout, size, torch=None, verify=False, check_time=lambda: None):
    """Retrain a primary model and verification policies on disjoint seeds."""
    if tuple(layout) not in (FULL, SMALL):
        raise ValueError('Unknown layout')
    small = tuple(layout) == SMALL
    times, signatures, totals = {}, {}, {}
    def build(offset, split, paired):
        check_time()
        return make(base+offset, n, size=size, split=split, stress=paired)
    def primary_rows(offsets, split):
        rows = []
        for i in offsets:
            w = build(i, split, False)
            r = replay(w, split, torch, verify)
            signatures[str(base+i)] = r.pop('signature')
            rows.append(r)
        return _pool(rows)
    def downstream(offsets, split):
        rows = []
        for i in offsets:
            w = build(i, split, True)
            r, signature = review(w, base+i, primary, True, torch, verify)
            signatures[str(base+i)] = signature
            rows.append(r)
        return {k: np.concatenate([r[k] for r in rows]) for k in (*CHANNELS, 'costs')}
    then = perf_counter()
    primary = learn(primary_rows([0] if small else [0, 1], 'train'),
                    primary_rows([10], 'dev'))['adaptive']
    times['primary'] = perf_counter() - then
    then = perf_counter()
    models = train_policy(downstream([40] if small else [2, 3], 'train'),
                          downstream([50] if small else [11], 'dev'))
    times['secondary'] = perf_counter()-then
    for role, start, count in [('standard', 20, layout[2]), ('stress', 30, layout[3])]:
        then = perf_counter()
        for i in range(start, start+count):
            w = build(i, 'test', role == 'standard')
            r, signature = review(w, base+i, primary, False, torch, verify)
            signatures[str(base+i)] = signature
            _merge(totals, evaluate(r, w, models, role == 'standard'))
            del w, r
        times[role] = perf_counter()-then
    serial = {k: {a: v.tolist() if isinstance(v, np.ndarray) else v for a, v in d.items()}
              for k, d in dict(models, primary=primary).items()}
    return dict(base=base, episodes=n, layout=list(layout), size=size,
                signatures=signatures, models=serial, totals=totals), times


def accumulate(progress, record):
    progress['completed'] += 1
    _merge(progress['totals'], record['totals'])
    progress['signatures'].append(fingerprint(record))
    for k, m in record['models'].items():
        if 'k' in m:
            progress['choices'].setdefault(k, Counter()).update([str(m['k'])])
    for group in ('standard', 'shared', 'half', 'stress', 'cheap', 'expensive'):
        row = record['totals'][group]
        for k, d in row.items():
            if k == 'adaptive':
                continue
            diff = d['loss'] - row['adaptive']['loss']
            progress['paired'].setdefault(group+'/'+k, Counter()).update(
                blocks=1, wins=int(diff > 0), ties=int(diff == 0), delta=diff, squares=diff**2)


def rates(v):
    return dict(coverage=round(v['answered']/v['n'], 7),
                answered_accuracy=(round(1-v['errors']/(64*v['answered']), 7)
                                   if v['answered'] else None),
                checked=round(v['opened']/v['n'], 7), mean_checks=round(v['checks']/v['n'], 6),
                cost=round(v['loss']/v['n']/UNIT, 7))


def summarize(progress):
    paired = {}
    for name, row in progress['paired'].items():
        group = name.split('/')[0]
        n = row['blocks']
        scale = UNIT * progress['totals'][group]['adaptive']['n']/n
        se = None
        if n > 1:
            variance = (row['squares']*n-row['delta']**2)/(n*(n-1))
            se = round(math.sqrt(variance/n)/scale, 8)
        paired[name] = dict(gain=round(row['delta']/n/scale, 8), standard_error=se,
                            wins=row['wins'], ties=row['ties'], blocks=n)
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                prices=list(PRICES), default_price=DEFAULT_PRICE, error_cost=UNIT,
                defer_cost=DEFER_COST, fixed_budgets=progress['choices'], paired=paired,
                rates={g: {p: rates(v) for p, v in d.items()} for g, d in progress['totals'].items()},
                totals=progress['totals'])
