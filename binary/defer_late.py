"""After the original window, compare previously silent devices and relays.

Fit associations using only past intact episodes, before opening any saved queue.
The 24 late device names are shuffled. Their identities alone reveal no grouping.
"""
import argparse
from pathlib import Path

import numpy as np

from defer_policy import align,begin,context,resume
from defer_resume import read
from defer_train import DEFAULT
from defer_world import stream
from logic_rules import load,save
from recovery_model import codes
from recovery_train import checkpoint
from sense_memory import remember
from sense_world import SEEDS,make
from source_groups import discover
from source_policy import residuals
from source_world import DEVICES,sample


def devices(seed):
    return DEVICES + np.random.default_rng([88210,seed]).permutation(2*DEVICES)


def extend(seed,mode):
    # IDs of the original devices remain unchanged. Learn which other IDs
    # share their errors without being given group labels or correct pairings.
    x,f,_ = make(seed,'train')
    ctx = context(seed,'group',mode)
    truth = codes(checkpoint(seed),remember(checkpoint(seed),x))
    old = residuals(ctx['table'],truth,sample(seed,f,52,mode))
    new = residuals(ctx['table'],truth,sample(seed,f,53))
    errors = np.empty((len(f),3*DEVICES),np.uint8)
    errors[:,:DEVICES] = old
    errors[:,devices(seed)] = np.column_stack([old,new])
    labels = np.array(discover(errors),np.int32)
    # The persisted mask refers to the original groups. Require compatibility.
    np.testing.assert_array_equal(labels[:DEVICES],ctx['labels'])
    return dict(table=ctx['table'],labels=labels)


def late_packets(seed,d,rows):
    names = devices(seed)
    # Hold the hidden physical state fixed. The first branch just retransmits
    # the three original reports four times each through different device IDs.
    relay = np.tile(d['initial'][rows],(1,4,1))
    relay[:,:,0] = names[relay[:,:,0]]
    other = sample(seed,d['factors'],54)
    order = other['order'][rows]
    index = rows[:,None],order
    new = np.stack([names[DEVICES+order],other['sensor'][index],other['bits'][index]],axis=2)
    return dict(relays=relay,independent=new)


def verify(seed,out,mode,policy,ctx):
    d = stream(seed,mode=mode)
    with np.load(out/f'traces-{seed}.npz',allow_pickle=False) as z:
        ids = z['episode']
        original = z['main_first'] if mode=='shared' else z['global_first']
        waiting = z['main_when' if mode=='shared' else 'global_when']<0
    if mode=='shared':
        q = read(out/f'open-{seed}.npz',('ids','pair','margin','seen'))
    else:
        _,early,q = begin(ctx,d['panel'],d['initial'],ids,policy)
        r = resume(ctx,q,q['ids'],d['mix'][early<0],policy)
        assert (early==-1).all() and not r['visits'].any()
        np.savez_compressed(out/f'global-open-{seed}.npz',**q)
        q = read(out/f'global-open-{seed}.npz',q.keys())
    rows = np.flatnonzero(waiting)
    rows = rows[align(q['ids'],ids[rows])]
    truth = codes(checkpoint(seed),d['reference'])[rows]
    prior = original[rows]
    summary = {}
    traces = dict(ids=q['ids'],prior=prior,truth=truth)
    for name,packets in late_packets(seed,d,rows).items():
        # Reorder the returns and join them to the serialized queue.
        result = resume(ctx,q,q['ids'][::-1],packets[::-1],policy)
        ans,t = result['answer'],result['when']
        right,done = ans==truth,t>=0
        summary[name] = dict(n=len(rows),opened=int(result['visits'].any(1).sum()),
            answered=int(done.sum()),correct=int(right.sum()),wrong=int((done&~right).sum()),
            pending=int((~done).sum()),caught=int((right&(prior!=truth)).sum()),
            overturned=int((done&~right&(prior==truth)).sum()),
            hist=np.bincount(t[done],minlength=DEVICES+1).tolist())
        for field in ('answer','when','visits'):
            traces[name+'_'+field] = result[field]
    np.savez_compressed(out/f'late-{mode}-{seed}.npz',**traces)
    return summary


def run(out):
    policy = load(out/'policies.json')['policies']['main']
    results = {}
    for mode in ('shared','global'):
        contexts = {s:extend(s,mode) for s in SEEDS}
        scores = [verify(s,out,mode,policy,contexts[s]) for s in SEEDS]
        total = {arm:{k:np.sum([r[arm][k] for r in scores],axis=0).tolist()
                      for k in scores[0][arm]} for arm in scores[0]}
        results[mode]=dict(total=total,labels={s:contexts[s]['labels'].tolist() for s in SEEDS})
        print(mode,total,flush=True)
    save(out/'late.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    run(p.parse_args().out)
