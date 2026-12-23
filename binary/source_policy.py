"""Learn source dependence, then decide whether another device is worth consulting."""
from collections import Counter
from functools import lru_cache

import numpy as np

from evidence_policy import partitions, schedule
from source_groups import discover, discover_unlabeled


def candidates(table, panels):
    """Use the stored sensor functions to obtain the two possible memories."""
    patterns, row = np.unique(panels,axis=0,return_inverse=True)
    pairs = [partitions(table,p) for p in patterns.tolist()]
    if not all(len(pair)==2 for pair in pairs):
        raise ValueError('This experiment requires exactly two candidate states')
    return np.array(pairs,np.uint8)[row]


def residuals(table, trusted, bank):
    """Only for training. Compare each reading with what the intact memory predicts."""
    expected = np.asarray(table,np.uint8)[trusted[:,None],bank['sensor']]
    return bank['bits'] ^ expected


def unlabelled(table,bank):
    """Normalize opposite sensor polarities without seeing which memory is correct."""
    choices = candidates(table,bank['panel'])
    start = np.asarray(table,np.uint8)[choices[:,:1],bank['sensor']]
    return bank['bits'] ^ start


def calibrate(table, trusted, bank):
    errors = residuals(table,trusted,bank)
    misses = int(errors.sum())
    if 2*misses >= errors.size:
        raise ValueError('Require better than chance sources')
    return dict(hits=int(errors.size-misses),misses=misses)


def fit_groups(table, trusted, bank, reliability):
    errors = residuals(table,trusted,bank)
    votes = unlabelled(table,bank)
    return dict(verified=discover(errors),unlabelled=discover_unlabeled(votes,**reliability),
                agreement=discover(votes))


@lru_cache(None)
def rule(hits,misses,limit,loss):
    return schedule(hits,misses,limit=limit,loss=loss)


def decide(groups, order, read, reliability, loss=100, mode='both'):
    """Call read(device) only for devices selected in this episode.

    An initial majority within a group contributes at most one vote. A split
    group contributes none. On an overall tie preserve the original majority.
    """
    if mode not in ('first','five','uncertain','both','always'):
        raise ValueError('Unknown checking strategy')
    log = []
    def ask(j):
        v = int(read(j))
        if v not in (0,1):
            raise ValueError('Expected a binary vote')
        log.append(2*j+v)
        return 2*v-1
    sums = Counter()
    for j in order[:3]:
        sums[groups[j]] += ask(j)
    raw = sum(sums.values())
    first = int(raw>0)
    if mode=='first' or (mode=='uncertain' and abs(raw)==3):
        return first,log
    if mode=='five':
        return int(raw+ask(order[3])+ask(order[4])>0),log
    a = sum(v<0 for v in sums.values())
    b = sum(v>0 for v in sums.values())
    available = len(set(groups)) - len(sums)
    limit = min(5,a+b+available)
    action = rule(reliability['hits'],reliability['misses'],limit,loss)
    for j in order[3:]:
        if a+b==limit or (mode!='always' and not action[a][b]):
            break
        group = groups[j]
        if group in sums:
            continue
        vote = sums[group] = ask(j)
        a += int(vote<0)
        b += int(vote>0)
    return (first if a==b else int(b>a)),log


def replay(table, groups, bank, reliability, loss=100, mode='both'):
    """Return selected internal codes and the actual sequence of paid readings."""
    pairs = candidates(table,bank['panel'])
    logs = np.full((len(pairs),7),-1,np.int8)
    selected = np.empty(len(pairs),np.uint8)
    records = zip(pairs.tolist(),bank['order'].tolist(),bank['sensor'].tolist(),
                  bank['bits'].tolist(),strict=True)
    for row,(pair,order,sensors,readings) in enumerate(records):
        def read(j):
            gate = sensors[j]
            if table[pair[0]][gate]==table[pair[1]][gate]:
                raise ValueError('Non-discriminating sensor')
            return readings[j] ^ table[pair[0]][gate]
        choice,log = decide(groups,order,read,reliability,loss,mode)
        selected[row] = pair[choice]
        logs[row,:len(log)] = log
    return selected,logs
