"""007. Compare fresh evidence with more fitting on matched spreadsheet tasks."""
from collections import Counter
from time import perf_counter

import numpy as np

from bound_experiment import OFFSETS, audit, measures, paired, rates
from bound_policy import DEFER, PRICE, SUPPORT, UNRESOLVED, WRONG, first_unique, score
from night_experiment import _merge, fingerprint
from trust_policy import FREEZE, POLICIES, apply, histories, train
from trust_world import groups, make

METHODS = POLICIES + ('selected', 'unique', 'decline')
HEADLINES = (('all', 'loss'), ('known', 'correct'), ('novel', 'wrong'), ('exception', 'wrong'))
COLUMNS = [f'{g}/{m}/{k}' for m in METHODS for g, k in HEADLINES]
CONTRASTS = (('checked','original'), ('checked','refit'), ('exposed','original'),
             ('weighted','checked'), ('selected','original'), ('checked','decline'))


def panel(seed, n, phase, torch=None, verify=False, guard=lambda: None):
    w = make(seed, n, phase)
    names = groups(phase)
    def rows(name):
        i = names.index(name)
        return slice(i*n, (i+1)*n)
    left, right = rows('twin_a'), rows('twin_b')
    public = {k:w[k] for k in ('available','demos','observed','order')}
    rng = np.random.default_rng([89301,seed])
    priorities = rng.permuted(np.broadcast_to(np.arange(64),w['order'].shape), axis=1)
    priorities[right] = priorities[left]
    public['check_order'] = priorities
    guard()
    views = histories(public, torch, verify, guard)
    for h in views:
        for a in h.values():
            if not np.array_equal(a[left], a[right]):
                raise AssertionError('Twin histories diverged')
    # Only the two distinct traces are returned by the search backend.
    data = [h[k] for h in views[:2] for k in ('stats','picks','split')]
    signature = fingerprint([a.tolist() for a in data])
    return views, w['truth'], signature, sum(a.size for a in data)


def evaluate(views, decisions, truth, n):
    active = views[0]
    decisions = dict(decisions)
    decisions['unique'] = active, first_unique(active['stats'])
    decisions['decline'] = active, (np.full(len(truth), DEFER), np.zeros(len(truth), np.int64))
    errors = {id(h):audit(h,truth) for h in views}
    names = np.repeat(groups('test'),n)
    masks = dict(all=slice(None), legacy=slice(0,8*n), feasible=slice(0,4*n),
                 twins=slice(6*n,8*n), novel=np.isin(names, ['unseen','median','distance']))
    masks.update({name:names==name for name in groups('test') if not name.startswith('twin_')})
    totals = {g:{} for g in masks}
    for m in METHODS:
        history, decision = decisions[m]
        if any(not np.array_equal(a[6*n:7*n], a[7*n:8*n]) for a in decision):
            raise AssertionError('Twin actions diverged')
        values = measures(decision,history,errors[id(history)])
        values['questions_after_four'] = np.maximum(decision[1]-FREEZE,0)
        for g, mask in masks.items():
            totals[g][m] = {k:int(v[mask].sum()) for k,v in values.items()}
    return totals


def block(base, n, torch=None, verify=False, guard=lambda: None):
    times, signatures = {}, {}
    start = perf_counter()
    views, truth, signatures['train'], count = panel(base, n, 'train', torch, verify, guard)
    policies = train(views, truth, n)
    signatures['policies'] = fingerprint({k:v.tolist() for k,v in policies.items()})
    times['training'] = perf_counter()-start
    start = perf_counter()
    views, truth, signatures['dev'], extra = panel(base+OFFSETS[1], n, 'dev', torch, verify, guard)
    count += extra
    predictions = apply(policies,views)
    dev = {k:int(score(*decision,audit(h,truth)).sum()) for k,(h,decision) in predictions.items()}
    selected = min(POLICIES, key=dev.get)
    times['selection'] = perf_counter()-start
    start = perf_counter()
    views, truth, signatures['test'], extra = panel(base+OFFSETS[2], n, 'test', torch, verify, guard)
    count += extra
    predictions = apply(policies,views)
    predictions['selected'] = predictions[selected]
    totals = evaluate(views, predictions, truth, n)
    scores = [totals[g][m][k] for m in METHODS for g,k in HEADLINES]
    record = dict(base=base, per_condition=n, comparisons=count, signatures=signatures,
                  dev_loss=dev, selected=selected, totals=totals, scores=scores)
    times['audit'] = perf_counter()-start
    return record, times


def blank():
    return dict(completed=0, totals={}, paired={}, signatures=[], scores=[], choices=Counter())


def accumulate(progress, record):
    progress['completed'] += 1
    progress['signatures'].append(fingerprint(record))
    progress['scores'].append(record['scores'])
    progress['choices'].update([record['selected']])
    _merge(progress['totals'], record['totals'])
    for group, methods in record['totals'].items():
        for a,b in CONTRASTS:
            primary, other = methods[a], methods[b]
            if primary['n'] != other['n']:
                raise ValueError('Mismatched experimental groups')
            row = progress['paired'].setdefault(f'{group}/{a}-{b}', {})
            for field in ('loss','correct','wrong','queries','answered'):
                diff = primary[field] - other[field]
                if field in ('wrong','loss','queries'):
                    diff = -diff
                row.setdefault(field,Counter()).update(blocks=1, n=primary['n'],
                    gain=diff, squares=diff**2, wins=int(diff>0), ties=int(diff==0))


def summarize(progress):
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                block_digests=progress['signatures'], block_scores=progress['scores'],
                score_columns=COLUMNS, selections=progress['choices'],
                offsets=list(OFFSETS), freeze=FREEZE, support=SUPPORT, wrong_cost=WRONG,
                defer_cost=UNRESOLVED, query_cost=PRICE, totals=progress['totals'],
                rates={g:{m:rates(x) for m,x in methods.items()}
                       for g,methods in progress['totals'].items()},
                paired={g:{k:paired(v) for k,v in row.items()}
                        for g,row in progress['paired'].items()})
