"""007 compares checking a frozen spreadsheet recipe with fitting new answers."""
import numpy as np

from bound_bank import library
from bound_experiment import audit, observe
from bound_policy import (DEFER, PRICE, SUPPORT, UNRESOLVED, WRONG,
                          decide, fit)
from bound_world import GROUPS as LEGACY

FREEZE = 4
POLICIES = ('original','exposed','refit','checked','weighted')
# 81 observable states in 006, subdivided by blind misses in each tier.
PARENTS = 81


def histories(public, torch=None, verify=False, guard=lambda:None):
    """All variants share the initial examples and first four chosen probes.

    The second trace follows those four probes, then random remaining rows.
    A row's random order is independent of the measured answer. Never select
    a check on the basis of how the candidate performs on it.
    """
    active = observe(public, True, torch, verify, guard)
    i = np.arange(len(public['order']))[:, None]
    keys = active['picks'][:, :FREEZE]
    # Independent fresh priorities are supplied separately for this control.
    order = public['check_order'].copy()
    order[i, keys] = np.arange(68,64,-1)
    priority = np.argsort(np.argsort(order, axis=1), axis=1)
    fixed = observe(dict(public, order=priority), False, torch, verify, guard)
    if not np.array_equal(fixed['picks'][:, :FREEZE], keys):
        raise AssertionError('Question histories diverged before the fork')
    for field in ('stats','states','split'):
        if not np.array_equal(active[field][:,:FREEZE+1], fixed[field][:,:FREEZE+1]):
            raise AssertionError('Inconsistent states before the fork')
    return active, fixed, freeze(fixed, public['observed'])


def freeze(refit, observed):
    """Freeze both finalists after four questions and collect fresh errors."""
    t = FREEZE
    frozen = {k:a.copy() for k,a in refit.items()}
    for key in ('stats','states','split'):
        frozen[key][:,t+1:] = frozen[key][:,t:t+1]
    ids = frozen['stats'][:, t, :, 0]
    questions = frozen['picks'][:,t:]
    table = library()[0]
    predicted = table[ids[:,None,:], questions[:,:,None]]
    answer = np.take_along_axis(observed, questions, axis=1)
    mistakes = (predicted != answer[:,:,None]).cumsum(axis=1)
    # The policy knows if each finalist failed zero, one, or multiple checks.
    buckets = np.minimum(mistakes,2)
    child = np.zeros_like(frozen['states'])
    child[:,t+1:] = 3*buckets[:,:,0] + buckets[:,:,1]
    frozen['states'] = 9*frozen['states'] + child
    return frozen


def learn_checked(states, wrong, weight):
    """Estimate action costs and pool sparse bins within their parent state."""
    policy = np.empty((9,PARENTS*9),dtype=np.int8)
    for t in range(8,-1,-1):
        costs = np.column_stack((WRONG*wrong[:,t], np.full(len(states), UNRESOLVED)))
        if t < 8:
            costs = np.column_stack((costs, future+PRICE))
        code = states[:,t]
        totals = np.zeros((policy.shape[1],costs.shape[1]),np.int64)
        np.add.at(totals,code,costs*weight[:,None])
        counts = np.bincount(code,minlength=policy.shape[1])
        # Fall back first across fresh-check bins, then across gap sizes.
        # Frequency weights do not manufacture additional observations.
        for width in (9,27):
            pooled = totals.reshape(-1,width,costs.shape[1]).sum(axis=1)
            support = counts.reshape(-1,width).sum(axis=1)
            if width == 9:
                thin = counts < SUPPORT
                fitted = totals.copy()
            else:
                thin = np.repeat(previous,9) < SUPPORT
            fitted[thin] = np.repeat(pooled,width,axis=0)[thin]
            previous = support
        policy[t] = fitted.argmin(axis=1)
        policy[t,np.repeat(support,27)==0] = DEFER
        future = costs[np.arange(len(code)),policy[t,code]]
    return policy


def train(views, truth, n):
    a, f, c = views
    old = (len(LEGACY)-1)*n
    errors = audit(a,truth)
    weighted = np.ones(len(truth),np.int64)
    # This is a training mixture assumption. Test-time decisions never
    # receive identities, frequencies or correctness labels.
    weighted[:n] = 4
    check_errors = audit(c,truth)
    return dict(original=fit(a['states'][:old],errors[:old])[0],
                exposed=fit(a['states'],errors)[0],
                refit=fit(f['states'],audit(f,truth))[0],
                checked=learn_checked(c['states'],check_errors,np.ones_like(weighted)),
                weighted=learn_checked(c['states'],check_errors,weighted))


def apply(policies, views):
    a,f,c=views
    histories_by_name = dict(original=a,exposed=a,refit=f,checked=c,weighted=c)
    return {name:(h,decide(policies[name],h['states'])) for name,h in histories_by_name.items()}
