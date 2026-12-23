"""Control that learns actions from past costs without enumerating alternative memories."""
import numpy as np


def key(row):
    return ''.join('?' if int(v)<0 else str(int(v)) for v in row)


def majority(x, fallback):
    if not len(x):
        return fallback
    counts = np.bincount(x)
    if 0 <= fallback < len(counts) and counts[fallback]==counts.max():
        return fallback
    return int(counts.argmax())


def fit_actions(train,validation,loss=100):
    """Train a decoder per action. Choose an action using separate validation episodes.

    Target is the recurrence's own intact memory. No error flags, true physical
    states, candidate sets, gate meanings or "ask now" labels enter training.
    """
    x,panels,probes = train
    y,vpanels,vprobes = validation
    actions = {}
    for row in np.unique(panels,axis=0):
        a = (panels==row).all(1)
        b = (vpanels==row).all(1)
        if not b.any():
            continue
        target = majority(x[a],-1)
        best = (loss*int((y[b]!=target).sum()),0,-1,[target,target])
        for j in range(probes.shape[1]):
            for count in range(1,probes.shape[2]+1,2):
                train_vote = probes[a,j,:count].sum(1) > count//2
                decoder = [majority(x[a][train_vote==bit],target) for bit in (0,1)]
                val_vote = vprobes[b,j,:count].sum(1) > count//2
                wrong = (np.array(decoder)[val_vote.astype(int)] != y[b]).sum()
                cost = loss*int(wrong) + count*int(b.sum())
                best = min(best,(cost,count,j,decoder))
        actions[key(row)] = list(best[1:])
    return actions


def apply(actions,prior,visible,observe):
    entry = actions.get(key(visible))
    if entry is None:
        return prior,False,[]
    count,j,decoder = entry
    log = [(j,int(observe(j))) for _ in range(count)]
    vote = int(sum(v for _,v in log)>count//2)
    return decoder[vote],True,log
