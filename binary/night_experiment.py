"""Matched learning and evaluation blocks for the adaptive evidence study."""
from collections import Counter
from hashlib import sha256
import json
import math
from time import perf_counter

import numpy as np

from night_features import replay
from night_policy import learn, policies, metrics, UNIT, READ_COST, SEARCH_COST, DEFER_COST
from night_world import make, AUDIT

FULL = (4, 2, 4, 2)
SMALL = (1, 1, 1, 1)
PHASES = ('train', 'dev', 'standard', 'stress')
OFFSETS = (0, 10, 20, 30)
FAMILIES = ('valid', 'inverted', 'pair', 'exception', 'random')
FIRST = 400000
STRIDE = 100
EPISODES = 61440
CONTROLS = ('fixed', 'memory', 'full_search', 'trust')


def fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _merge(dest, source):
    for name, by_policy in source.items():
        group = dest.setdefault(name, {})
        for policy, counts in by_policy.items():
            group.setdefault(policy, Counter()).update(counts)


def _evaluate(rows, world, models, stress):
    # The entire decision sequence is frozen before we consult clean scores.
    decisions = policies(models, rows['passive'], rows['active'])
    if stress:
        twin = world['twin']
        paired = np.flatnonzero(twin >= 0)
        for decision in decisions.values():
            for values in decision.values():
                if not np.array_equal(values[paired], values[twin[paired]]):
                    raise AssertionError('Observationally identical twins received different decisions')
    suite = 'stress' if stress else 'standard'
    groups = {suite: slice(None)}
    for i, name in enumerate(FAMILIES):
        if stress and i == 4:
            name = 'common_fault'
        groups[suite+'/'+name] = world['family'] == i
    for level in np.unique(world['noise']):
        groups[suite+'/noise_'+str(level)] = world['noise'] == level
    return {k: {p: metrics(d, rows['errors'], mask) for p, d in decisions.items()}
            for k, mask in groups.items()}


def _pool(rows):
    return {k: np.concatenate([r[k] for r in rows], axis=0)
            for k in ('passive', 'active', 'errors')}


def block(base, n=EPISODES, layout=FULL, size='full', torch=None, verify=False,
          check_time=lambda: None):
    """Fit on independent seeds, freeze a policy, then score two fresh suites."""
    panels, signatures, timings, totals = {}, {}, {}, {}
    for role, offset, count in zip(PHASES, OFFSETS, layout, strict=True):
        if role == 'standard':
            check_time()
            then = perf_counter()
            policies_fit = learn(panels['train'], panels['dev'])
            panels.clear()
            timings['learn'] = perf_counter()-then
        then = perf_counter()
        training = role in ('train', 'dev')
        split = role if training else 'test'
        stress = role == 'stress'
        rows = []
        for seed in range(base + offset, base + offset + count):
            check_time()
            w = make(seed, n, size=size, stress=stress, split=split)
            r = replay(w, split, torch, verify)
            signatures[str(seed)] = r.pop('signature')
            if training:
                rows.append(r)
            else:
                _merge(totals, _evaluate(r, w, policies_fit, stress))
            del w, r
        if training:
            panels[role] = _pool(rows)
        timings[role] = perf_counter() - then
    models = {k: dict(m, pre=m['pre'].tolist(), post=m['post'].tolist())
              for k, m in policies_fit.items()}
    return dict(base=base, episodes=n, layout=list(layout), size=size, signatures=signatures,
                models=models, totals=totals), timings


def blank():
    return dict(completed=0, totals={}, paired={}, choices={}, signatures=[])


def accumulate(rollup, record):
    """Paired uncertainty is measured across whole retrained blocks."""
    totals = record['totals']
    _merge(rollup['totals'], totals)
    rollup['completed'] += 1
    rollup['signatures'].append(fingerprint(record))
    for name, model in record['models'].items():
        rollup['choices'].setdefault(name+'_support', Counter()).update([str(model['support'])])
    budget = str((record['models']['fixed']['start'] + 1)*12)
    rollup['choices'].setdefault('fixed_budget', Counter()).update([budget])
    for suite in ('standard', 'stress'):
        r = totals[suite]
        for k in CONTROLS:
            delta = r[k]['loss'] - r['adaptive']['loss']
            counter = rollup['paired'].setdefault(suite+'/'+k, Counter())
            counter.update(delta=delta, squared=delta**2, wins=int(delta > 0),
                           ties=int(delta == 0), blocks=1)


def rates(v):
    n = v['n']
    return dict(cost_per_episode=round(v['loss']/(UNIT*n), 7),
                coverage=round(v['answered']/n, 7),
                answered_accuracy=(round(1-v['errors']/(AUDIT*v['answered']), 7)
                                   if v['answered'] else None),
                mean_evidence=round(v['probes']/n, 5), search_fraction=round(v['opened']/n, 7))


def summarize(rollup):
    paired = {}
    for name, m in rollup['paired'].items():
        group = name.split('/')[0]
        count = m['blocks']
        scale = UNIT * (rollup['totals'][group]['adaptive']['n']//count)
        mean = m['delta'] / count
        se = None
        if count > 1:
            variance = (m['squared']*count - m['delta']**2)/(count*(count-1))
            se = round(math.sqrt(variance/count)/scale, 8)
        paired[name] = dict(gain=round(mean/scale, 8), standard_error=se,
                            wins=m['wins'], ties=m['ties'], blocks=count)
    return dict(completed=rollup['completed'], evidence_cost=READ_COST, search_cost=SEARCH_COST,
                defer_cost=DEFER_COST, error_cost=UNIT, audit_bits=AUDIT,
                digest=fingerprint(rollup['signatures']), choices=rollup['choices'],
                paired=paired, rates={s: {k: rates(v) for k, v in d.items()}
                                      for s, d in rollup['totals'].items()},
                totals=rollup['totals'])
