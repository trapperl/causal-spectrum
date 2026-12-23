"""Reopen the saved deferrals and generate matched sequences of new readings.

Simulation and scoring only. The learner sees the pair, opening evidence and
reports, never the row indices, true states, or switch schedule.
"""
from pathlib import Path

import numpy as np

from defer_policy import begin, context
from defer_world import stream
from logic_rules import load
from recovery_model import codes
from recovery_train import checkpoint
from recovery_verify import key as scoring_key
from source_world import sample


def pending(seed, split='long', repeats=10, key=43):
    """Replay the original opening, keeping every deferred row, including ties."""
    policy = load(Path(__file__).with_name('defer-results')/'policies.json')['policies']['main']
    d = stream(seed,split,repeats,key)
    first,_,queue = begin(context(seed,policy['unit']),d['panel'],d['initial'],
                          np.arange(len(d['panel'])),policy)
    rows = queue['ids']
    # Score only after the policy has independently selected the queue.
    truth = codes(checkpoint(seed),d['reference'][rows])
    return dict(pair=queue['pair'],margin=queue['margin'],first=first[rows],
                truth=truth,rows=rows)


def observe(seed, pair, which, key, mode='shared'):
    """Return three (device, sensor, bit) reports per case and tick.

    which[i,t] selects a member of pair[i]. Both states offer identical
    distinguishing gates. A paired change therefore toggles only the reported
    bits for that tick. Upstream noise is redrawn each tick, shared within it
    according to mode. Prefixes are reproducible across different horizons.
    """
    pair,which = np.asarray(pair),np.asarray(which)
    if (pair.ndim!=2 or pair.shape[1]!=2 or pair.dtype.kind not in 'iu'
            or (pair<0).any() or (pair>7).any()):
        raise ValueError('Expected two internal three-bit codes per row')
    if (which.ndim!=2 or len(which)!=len(pair) or which.shape[1]<1
            or which.dtype.kind not in 'biu' or not ((which==0) | (which==1)).all()):
        raise ValueError('Expected a binary trajectory for each pair')
    if isinstance(key,bool) or not isinstance(key,(int,np.integer)) or key<0:
        raise ValueError('Expected a nonnegative integer key')
    _,lookup = scoring_key(seed)
    physical = np.argsort(lookup)[pair]
    if not (physical.sum(axis=1)==7).all():
        raise ValueError('The two memories must be complementary physical states')

    reports = np.empty((*which.shape,3,3),np.uint8)
    rows = np.arange(len(pair))
    for t,choice in enumerate(which.T):
        state = physical[rows,choice.astype(np.uint8)]
        factors = (state[:,None] & [4,2,1]) != 0
        # Separate the later draws from the original opening, even for key=43.
        split = (int(key)<<64) | (88301<<32) | t
        bank = sample(seed,factors,split,mode)
        device = bank['order'][:,:3]
        reports[:,t,:,0] = device
        reports[:,t,:,1] = bank['sensor'][rows[:,None],device]
        reports[:,t,:,2] = bank['bits'][rows[:,None],device]
    return reports


def trajectory(d,seed,key,train=False):
    """Draw a schedule, then simulate a noisy log. Never pass the schedule to inference."""
    rng = np.random.default_rng([88302,seed,key])
    n = len(d['pair'])
    k = rng.integers(2,15,size=n) if train else rng.integers(3,14,size=n)
    changed = rng.integers(2,size=n)
    flip = (np.arange(16)>=k[:,None]) & changed[:,None].astype(bool)
    which = (d['truth']==d['pair'][:,1])[:,None] ^ flip
    reports = observe(seed,d['pair'],which,key)
    wrong = (d['first']!=d['truth'])
    return reports,wrong[:,None]^flip,k,2*wrong+changed
