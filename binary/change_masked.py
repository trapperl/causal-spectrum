"""Learn temporal persistence by predicting withheld sensors, with no clean tapes."""
import argparse
import json
from pathlib import Path

import numpy as np

from change_policy import evidence,history
from change_train import DEFAULT
from change_world import observe,pending,trajectory
from defer_policy import context,votes
from sense_world import SEEDS


def blind_views(ctx,pair,first,reports):
    """Predict the third sensor. Remove every report sharing its source at that tick."""
    n,t = reports.shape[:2]
    group = ctx['labels'][reports[:,:,:,0]]
    hidden = group[:,:,2]
    # One source vote from the first two. Matching votes count once, conflicts cancel.
    kept = []
    p = np.repeat(pair,t,axis=0)
    direction = np.where(first==pair[:,1],1,-1).astype(np.int16)
    for j in range(3):
        _,sign = votes(ctx,p,reports[:,:,j].reshape(-1,3))
        aligned = direction[:,None]*sign.reshape(n,t)
        if j==2:
            target = aligned
        else:
            kept.append(np.where(group[:,:,j]==hidden,0,aligned))
    summed = kept[0]+kept[1]
    seen = np.where(group[:,:,0]==group[:,:,1],np.sign(summed),summed)
    return seen,target


def decode_path(support,penalty):
    """Two-state Viterbi recurrence with any number of flips. False matches first."""
    x = np.asarray(support)
    if (x.ndim!=2 or not x.shape[1] or x.dtype.kind!='i' or
            (np.abs(x.astype(int))>3).any() or not isinstance(penalty,int) or penalty<0):
        raise ValueError('Expected signed votes and a nonnegative integer penalty')
    n,t = x.shape
    # The better predecessor of state b either stayed in b or switched into b.
    # Equal scores favor staying. A tie at the last time favors the proposal.
    left = x[:,0].astype(np.int32)
    right = -left
    flip = np.zeros((n,t,2),bool)
    for i in range(1,t):
        flip[:,i,0] = right-penalty>left
        flip[:,i,1] = left-penalty>right
        left,right = (np.maximum(left,right-penalty)+x[:,i],
                      np.maximum(right,left-penalty)-x[:,i])
    tape = np.empty((n,t),bool)
    tape[:,-1] = right>left
    for i in range(t-1,0,-1):
        tape[:,i-1] = tape[:,i] ^ np.where(tape[:,i],flip[:,i,1],flip[:,i,0])
    return tape


def fit(views):
    """Use only held-out sensor prediction errors. No history labels or endpoints."""
    x,y = (np.concatenate(items) for items in zip(*views))
    if not np.isin(y,[-1,1]).all():
        raise ValueError('Expected a distinguishing target')
    misses = [int((decode_path(x,p)!=(y<0)).sum()) for p in range(13)]
    return dict(n=len(x),targets=int(y.size),misses=misses,penalty=misses.index(min(misses)))


def train():
    views = []
    for seed in SEEDS:
        d = pending(seed,'train',4,61)
        reports,_,_,_ = trajectory(d,seed,71,train=True)
        # Simulation uses truth to *generate* reports. Only observations cross this boundary.
        views.append(blind_views(context(seed),d['pair'],d['first'],reports))
    return fit(views)


def counts(tape,predicted):
    wrong,actual_n = history(tape)
    guess,pred_n = history(predicted)
    label_match = wrong==guess
    count_match = actual_n==pred_n
    result = dict(n=len(tape),both=int(label_match.sum()),
                wrong_guess_correct=int((tape[:,0]==predicted[:,0]).sum()),
                changed_correct=int(((actual_n>0)==(pred_n>0)).sum()),
                final_correct=int((tape[:,-1]==predicted[:,-1]).sum()),
                count_correct=int(count_match.sum()),
                initial_and_count=int((label_match & count_match).sum()),
                stable=int((actual_n==0).sum()),
                false_change=int(((actual_n==0) & (pred_n>0)).sum()),
                missed_change=int(((actual_n>0) & (pred_n==0)).sum()))
    if tape.shape==predicted.shape:
        result['exact_path'] = int((tape==predicted).all(1).sum())
    return result


def three_votes(x):
    """Simple control. Summarize three consecutive windows by majority."""
    return np.column_stack([part.sum(1)<0 for part in (x[:,:5],x[:,5:11],x[:,11:])])


def run(seed,policy,out):
    d = pending(seed)
    pair,first = d['pair'],d['first']
    reports,tape,_,_ = trajectory(d,seed,73)
    ctx = context(seed)
    x = evidence(ctx,pair,first,reports)
    p = policy['penalty']
    guess = decode_path(x,p)
    # New intervention. Every case returns to its starting state, with unseen
    # two-switch histories, fresh noise and independently randomized boundaries.
    rng = np.random.default_rng([88304,seed])
    a = rng.integers(3,7,size=len(x))
    b = rng.integers(10,14,size=len(x))
    middle = (np.arange(16)>=a[:,None]) & (np.arange(16)<b[:,None])
    which = (d['truth']==pair[:,1])[:,None] ^ middle
    returned = (d['truth']!=first)[:,None] ^ middle
    alternate = observe(seed,pair,which,75)
    # Add a matched, stationary partner. Pair order is not available to the decoder.
    fixed = observe(seed,pair,which^middle,75)
    np.testing.assert_array_equal(fixed[~middle],alternate[~middle])
    stable = returned^middle
    z = evidence(ctx,pair,first,fixed)
    y = evidence(ctx,pair,first,alternate)
    back = decode_path(y,p)
    stayed = decode_path(z,p)
    np.savez_compressed(out/f'masked-{seed}.npz',guess=guess,returned=returned,
                        returned_support=y,back=back,stable_support=z,stayed=stayed)
    return dict(main=counts(tape,guess),no_penalty=counts(tape,decode_path(x,0)),
                returned=counts(returned,back),stationary=counts(stable,stayed),
                bins_returned=counts(returned,three_votes(y)),
                bins_stationary=counts(stable,three_votes(z)))


def bench(out):
    policy = train()
    print('masked fit',policy)
    totals,worlds = {},{}
    for seed in SEEDS:
        worlds[seed] = run(seed,policy,out)
        for name,result in worlds[seed].items():
            row = totals.setdefault(name,{})
            for k,v in result.items():
                row[k] = row.get(k,0)+v
    print(totals)
    (out/'masked.json').write_text(json.dumps(dict(policy=policy,worlds=worlds,totals=totals),
                                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    out = p.parse_args().out
    out.mkdir(exist_ok=True,parents=True)
    bench(out)
