"""Finite-context verification. Only observed bits enter learning and action choice."""
from functools import lru_cache

import numpy as np

from logic_rules import fit, predict
from recovery_model import codes


def partitions(table, visible):
    """Memories with the observed signature. Negative entries have not been seen."""
    return tuple(i for i,row in enumerate(table)
                 if all(v < 0 or v == x for v,x in zip(visible,row,strict=True)))


def separating(table, states):
    """Only observations whose predicted values can separate surviving states."""
    return tuple(j for j in range(len(table[0]))
                 if len({table[s][j] for s in states}) > 1)


def schedule(hits, misses, limit=9, loss=100):
    """Two-state finite-horizon risk minimization in integer units.

    Both weights have denominator (hits+misses)**t, up to the common prior.
    Multiply costs to the full horizon denominator before comparing actions.
    """
    if min(hits,misses,limit,loss) < 0 or hits + misses == 0:
        raise ValueError('Bad counts, horizon or loss')
    actions = [[0]*(limit+1) for _ in range(limit+1)]
    @lru_cache(None)
    def risk(a,b):
        left = hits**a * misses**b
        right = misses**a * hits**b
        scale = (hits+misses)**(limit-a-b)
        stop = loss*min(left,right)*scale
        if a+b == limit:
            return stop
        probe = (left+right)*scale + risk(a+1,b) + risk(a,b+1)
        actions[a][b] = int(probe < stop)
        return min(probe,stop)
    risk(0,0)
    return actions


def learn(model, memory, observations, calibration, readings, loss=100):
    """Learn sensor response functions on clean trajectories, then estimate noise."""
    width = len(model['groups'])
    domain = ((np.arange(1<<width)[:,None] >> np.arange(width)) & 1).astype(np.uint8)
    idx = codes(model,memory)
    examples = []
    for col in range(len(domain)):
        # Require a repeatable raw recurrent state for every code we may restore.
        unique = np.unique(memory[idx==col],axis=0)
        if len(unique) != 1:
            raise ValueError('Need one known recurrent state per code')
        examples.append(unique[0].tolist())
    rule = fit(domain[idx],observations,width=width,mode='robust')
    table = predict(rule,domain)
    if (table < 0).any():
        raise ValueError('Sensor mappings not determined')
    expected = table[codes(model,calibration)]
    hits = int((expected == readings).sum())
    misses = int(readings.size-hits)
    if hits <= misses:
        raise ValueError('Measurements no better than chance')
    return dict(table=table.tolist(),memory=examples,hits=hits,misses=misses,
                loss=loss,actions=schedule(hits,misses,loss=loss))


def decide(policy, prior, visible, observe, mode='active'):
    """The callback reveals one reading only after an action is chosen.

    Two survivors are the largest possible class in this benchmark. A larger
    or empty class is explicitly unresolved. Preserve the prior on a tie.
    No unknown state is counted as verified.
    """
    table = policy['table']
    candidates = partitions(table,visible)
    options = separating(table,candidates)
    limit = len(policy['actions'])-1
    log = []
    def ask(j):
        bit = int(observe(j))
        log.append((j,bit))
        return bit
    if not 1 <= len(candidates) <= 2:
        return prior,False,log
    if len(candidates)==1:
        if mode in ('always','once'):
            for _ in range(limit if mode=='always' else 1):
                ask(next(j for j,v in enumerate(visible) if v<0))
        return candidates[0],True,log
    left,right = candidates
    fallback = prior
    if mode == 'repeat':
        # A fresh sample of an already seen sensor has the same likelihood
        # under both candidates, regardless of the value returned.
        seen = [j for j,x in enumerate(visible) if x>=0]
        for k in range(limit):
            ask(seen[k%len(seen)])
        return fallback,False,log
    if mode == 'passive' or not options:
        return fallback,False,log
    if mode not in ('active','always','once','single_source'):
        raise ValueError('Unknown policy')
    a = b = 0
    while a+b < limit:
        if mode == 'once' and a+b:
            break
        if mode in ('active','single_source') and not policy['actions'][a][b]:
            break
        # Exchangeable noise model. Rotate among equally informative options.
        j = options[0 if mode=='single_source' else (a+b)%len(options)]
        bit = ask(j)
        if bit == table[left][j]:
            a += 1
        else:
            b += 1
    if a == b:
        return fallback,False,log
    return (left if a>b else right),True,log
