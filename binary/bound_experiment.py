"""006. Audit the limits of a binary spreadsheet learner on new tasks."""
from collections import Counter
import math
from time import perf_counter

import numpy as np

from bound_bank import library
from bound_policy import (DEFER, NEW, OLD, HORIZON, PRICE, SUPPORT, UNRESOLVED,
                          WRONG, decide, features, first_unique, fit, fixed_budget, score)
from bound_search import trace
from bound_world import GROUPS, make
from night_experiment import _merge, fingerprint

OFFSETS = (0, 10, 20)
CONTRASTS = ('random', 'fixed', 'unique', 'forced', 'old_only', 'decline')
SCALARS = ('loss', 'answered', 'wrong', 'correct', 'queries')


def panel(seed, n, heldout=False):
    """Keep all examples of the unfamiliar operation out of training and selection."""
    world = make(seed, n)
    if heldout:
        return world
    keep = np.repeat(np.array(GROUPS) != 'unseen', n)
    return {key: a[keep] for key, a in world.items()}


def observe(world, directed, torch=None, verify=False, guard=lambda:None):
    """Spend only the currently requested row for each trajectory prefix.

    Record all prefixes for offline evaluation. Actions through a stop must
    be invariant to every later answer. No clean outputs enter this function.
    """
    table, old = library()
    allowed, demo, values = world['available'], world['demos'], world['observed']
    ix = np.arange(len(values))
    remaining = allowed.copy()
    remaining[ix[:, None], demo] = False
    def ask(step, chosen):
        if not remaining[ix, chosen].all():
            raise AssertionError('Unavailable or repeated question')
        remaining[ix, chosen] = False
        return values[ix, chosen]
    stats, picks, split = trace(table, old, demo, np.take_along_axis(values, demo, 1),
                               allowed, world['order'], ask, directed=directed,
                               torch=torch, verify=verify, guard=guard, return_split=True)
    return dict(stats=stats, picks=picks, split=split, states=features(stats, split))


def audit(history, target):
    """One bit of retrospective feedback for each leading recipe on each prefix."""
    bank, _ = library()
    ids = history['stats'][..., 0]
    return (bank[ids] != target[:, None, None, :]).any(axis=-1)


def choices(active, random, trained):
    """Run frozen policies without targets, family labels or reference answers."""
    stats, states = active['stats'], active['states']
    n = len(states)
    adaptive, fixed, k, random_policy = trained
    end = np.full(n, HORIZON, np.int64)
    # Original formula bank only, forced joint winner and full abstention
    # control for the gains from expansion, testing, and withholding judgment.
    final = stats[:, -1, :, 1].argmin(axis=1)
    return dict(learned=decide(adaptive, states),
                random=decide(random_policy, random['states']),
                fixed=decide(fixed, states, k),
                unique=first_unique(stats),
                forced=(final, end),
                old_only=(np.full(n, OLD), end),
                decline=(np.full(n, DEFER), np.zeros(n, np.int64)))


def measures(decision, history, wrong):
    action, stop = decision
    idx = np.arange(len(action))
    answered = action != DEFER
    errors = answered & wrong[idx, stop, np.minimum(action, NEW)]
    ids = history['stats'][idx, stop, np.minimum(action, NEW), 0]
    first = history['stats'][:, 0, 0, 0]
    initial_wrong = wrong[:, 0, OLD]
    return dict(n=np.ones_like(stop), answered=answered, wrong=errors,
                correct=answered & ~errors, old=action == OLD, extended=action == NEW,
                defer=~answered, queries=stop, asked=stop > 0,
                revised=answered & (ids != first), repaired=answered & ~errors & initial_wrong,
                spoiled=errors & ~initial_wrong, loss=score(action, stop, wrong))


def evaluate(n, histories, decisions, target):
    # The evaluator alone knows which pairs are indistinguishable twins.
    left, right = slice(-2*n, -n), slice(-n, None)
    errors = {}
    for key, h in histories.items():
        for field in ('stats', 'picks', 'split', 'states'):
            if not np.array_equal(h[field][left], h[field][right]):
                raise AssertionError('Twin observations diverged')
        errors[key] = audit(h, target)
    masks = dict(all=slice(None), twins=slice(-2*n, None),
                 outside=slice(4*n, 6*n), feasible=slice(0, 4*n))
    masks.update({name:slice(i*n,(i+1)*n) for i,name in enumerate(GROUPS[:6])})
    results = {name:{} for name in masks}
    for method, decision in decisions.items():
        if any(not np.array_equal(x[left], x[right]) for x in decision):
            raise AssertionError('An action distinguishes invisible differences')
        key = 'random' if method == 'random' else 'active'
        metrics = measures(decision, histories[key], errors[key])
        for name, mask in masks.items():
            results[name][method] = {k:int(v[mask].sum()) for k,v in metrics.items()}
    return results


def block(base, n, torch=None, verify=False, guard=lambda:None):
    table, old = library()
    comparisons = 0
    signatures = {}
    times = {}
    def rollout(w, stage, directed):
        nonlocal comparisons
        guard()
        h = observe({k:w[k] for k in ('available','demos','observed','order')},
                    directed, torch, verify, guard)
        comparisons += sum(h[k].size for k in ('stats', 'picks', 'split'))
        signatures[stage] = fingerprint([h[k].tolist() for k in ('stats','picks','split')])
        return h

    start = perf_counter()
    practice = panel(base+OFFSETS[0], n)
    directed = rollout(practice, 'train', True)
    adaptive, fixed = fit(directed['states'], audit(directed, practice['truth']))
    random = rollout(practice, 'random_train', False)
    random_policy, _ = fit(random['states'], audit(random, practice['truth']))
    times['training'] = perf_counter()-start
    start = perf_counter()
    dev = panel(base+OFFSETS[1], n)
    validation = rollout(dev, 'development', True)
    k = fixed_budget(fixed, validation['states'], audit(validation, dev['truth']))
    trained = adaptive, fixed, k, random_policy
    times['selection'] = perf_counter()-start
    start = perf_counter()
    test = panel(base+OFFSETS[2], n, True)
    histories = dict(active=rollout(test, 'test', True), random=rollout(test, 'random_test', False))
    decisions = choices(histories['active'], histories['random'], trained)
    totals = evaluate(n, histories, decisions, test['truth'])
    times['audit'] = perf_counter()-start
    policies = [p.tolist() for p in (adaptive, fixed, random_policy)]
    record = dict(base=base, per_condition=n, old=old, added=len(table)-old,
                  comparisons=comparisons, signatures=signatures, fixed_budget=k,
                  policies=policies, totals=totals)
    return record, times


def blank():
    return dict(completed=0, totals={}, paired={}, signatures=[], budgets=Counter())


def accumulate(progress, record):
    progress['completed'] += 1
    progress['signatures'].append(fingerprint(record))
    progress['budgets'].update([str(record['fixed_budget'])])
    _merge(progress['totals'], record['totals'])
    for group, arms in record['totals'].items():
        primary = arms['learned']
        for method in CONTRASTS:
            other = arms[method]
            if primary['n'] != other['n']:
                raise ValueError('Unmatched workloads')
            row = progress['paired'].setdefault(group+'/vs_'+method, {})
            for field in SCALARS:
                diff = primary[field] - other[field]
                if field not in ('correct', 'answered'):
                    diff = -diff
                row.setdefault(field, Counter()).update(
                    blocks=1, n=primary['n'], gain=diff, squares=diff**2,
                    wins=int(diff>0), ties=int(diff==0))


def rates(x):
    n = x['n']
    return dict(coverage=round(x['answered']/n, 7), false_answers=round(x['wrong']/n, 7),
                correct=round(x['correct']/n, 7), mean_queries=round(x['queries']/n, 6),
                mean_loss=round(x['loss']/n, 6),
                accuracy_when_answered=round(x['correct']/x['answered'], 7)
                if x['answered'] else None)


def paired(x):
    # Independent, equally sized blocks retain correlations between twins
    # and between policies sharing a calibration, task and observation tape.
    b = x['blocks']
    se = None if b < 2 else math.sqrt((b*x['squares'] - x['gain']**2)/(b-1))/x['n']
    return dict(gain=round(x['gain']/x['n'], 8), se=round(se, 8) if b > 1 else None,
                wins=x['wins'], ties=x['ties'], blocks=b)


def summarize(progress):
    bank, old = library()
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                old_classes=old, added_classes=len(bank)-old,
                offsets=list(OFFSETS), support=SUPPORT, wrong_cost=WRONG, defer_cost=UNRESOLVED,
                query_cost=PRICE, fixed_budgets=progress['budgets'],
                rates={g:{k:rates(v) for k,v in arms.items()}
                       for g,arms in progress['totals'].items()},
                paired={g:{k:paired(v) for k,v in row.items()}
                        for g,row in progress['paired'].items()},
                totals=progress['totals'])
