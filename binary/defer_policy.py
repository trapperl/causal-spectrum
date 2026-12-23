"""Binary competing memories, learned deferral and online evidence admission."""
from pathlib import Path

import numpy as np

from logic_rules import load
from source_policy import candidates
from source_train import previous


def context(seed, unit='group', wiring='shared'):
    source = load(Path(__file__).with_name('source-results')/f'{seed}.json')
    labels = source['groups'][wiring]['verified']
    if unit == 'device':
        labels = list(range(len(labels)))
    elif unit != 'group':
        raise ValueError('Unknown source unit')
    return dict(table=np.array(previous(seed)['table'],np.uint8),
                labels=np.array(labels,np.int32))


def votes(ctx, pair, report):
    """Map a reading to -1, 0 or +1. Zero cannot distinguish the two memories."""
    device,gate,bit = report.T
    left,right = ctx['table'][pair,gate[:,None]].T
    sign = (right==bit).astype(np.int16) - (left==bit).astype(np.int16)
    return ctx['labels'][device],sign


def opening(ctx, panel, initial):
    """Use the earlier learned equivalence classes and collapse duplicate votes."""
    pair = candidates(ctx['table'].tolist(),panel)
    support = np.zeros((len(pair),len(ctx['labels'])),np.int16)
    seen = np.zeros(len(pair),np.int32)
    rows = np.arange(len(pair))
    for report in initial.transpose(1,0,2):
        group,weight = votes(ctx,pair,report)
        support[rows,group] += weight
        seen |= (weight!=0).astype(np.int32)<<group
    raw = support.sum(1)
    first = pair[rows,(raw>0).astype(int)]
    margin = np.sign(support).sum(1,dtype=np.int16)
    return pair,margin,seen,first


def update(ctx, pair, margin, seen, report, gate):
    """Update one clock tick. Only a measurement with unequal predictions can vote."""
    group,weight = votes(ctx,pair,report)
    flag = np.int32(1)<<group
    fresh = (seen & flag)==0
    use = (weight!=0) & (((gate & 1)!=0) & fresh | ((gate & 2)!=0) & ~fresh)
    seen = seen | np.where(use,flag,0)
    return margin + weight*use,seen,use


def path(ctx, state, reports, gate):
    """Training counterfactual. Replay the full trajectory without early stopping."""
    pair,margin,seen,_ = state
    scores = [margin]
    changes = []
    for report in reports.transpose(1,0,2):
        margin,seen,use = update(ctx,pair,margin,seen,report,gate)
        scores.append(margin)
        changes.append(use)
    return np.stack(scores,axis=1),np.stack(changes,axis=1)


def begin(ctx, panel, initial, identifiers, policy):
    if (identifiers.shape!=(len(panel),) or len(np.unique(identifiers))!=len(panel)
            or initial.shape!=(len(panel),3,3)):
        raise ValueError('Expected one handle and three initial readings per case')
    pair,margin,seen,first = opening(ctx,panel,initial)
    decide = np.abs(margin)>=policy['start']
    choice = pair[np.arange(len(pair)),(margin>0).astype(int)].astype(np.int16)
    answer = np.where(decide,choice,-1)
    waiting = ~decide
    # No reference state, outcome, trial position, raw readings or future schedule.
    pending = dict(ids=identifiers[waiting],pair=pair[waiting],
                   margin=margin[waiting],seen=seen[waiting])
    return first,answer,pending


def align(expected,received):
    """Match interleaved returns to stored cases by opaque handle alone."""
    if (expected.ndim!=1 or received.ndim!=1 or len(received)!=len(expected)
            or len(np.unique(expected))!=len(expected)):
        raise ValueError('Wrong or duplicate case handles')
    index = np.argsort(received)
    pos = np.searchsorted(received,expected,sorter=index)
    if (pos>=len(received)).any() or not np.array_equal(received[index[pos]],expected):
        raise ValueError('Unmatched case handle')
    return index[pos]


def resume(ctx, pending, ids, reports, policy):
    if (ids.ndim!=1 or reports.ndim!=3 or reports.shape[0]!=len(ids)
            or reports.shape[2]!=3):
        raise ValueError('Expected one case per row and three fields per report')
    order = align(pending['ids'],ids)
    pair = pending['pair']
    margin = pending['margin'].copy()
    seen = pending['seen'].copy()
    n = len(pair)
    answer = np.full(n,-1,np.int16)
    when = np.full(n,-1,np.int16)
    visits = np.zeros((n,reports.shape[1]),bool)
    for t in range(reports.shape[1]):
        active = np.flatnonzero(when<0)
        if not len(active):
            break
        margin[active],seen[active],visits[active,t] = update(
            ctx,pair[active],margin[active],seen[active],reports[order[active],t],policy['gate'])
        commit = active[visits[active,t] & (np.abs(margin[active])>=policy['later'])]
        answer[commit] = pair[commit,(margin[commit]>0).astype(int)]
        when[commit] = t+1
    return dict(ids=pending['ids'],answer=answer,when=when,visits=visits,
                margin=margin,seen=seen)
