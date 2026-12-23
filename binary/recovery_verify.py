"""Independently replay the single-tap experiment using the simulator's scoring key."""
import argparse
from pathlib import Path

import numpy as np

from logic_rules import load
from recovery_train import checkpoint, DEFAULT
from recovery_world import make_stream, wiring
from sense_world import SEEDS, channels


def key(seed):
    """Map all eight physical V,A,T states into saved group order and orientation."""
    model = checkpoint(seed)
    channel = channels(seed)
    factors = {channel[name][0]:bit for name,bit in
               [('vision',4),('audio',2),('touch',1)]}
    order, lookup = [], np.zeros(8,dtype=np.uint8)
    for j,group in enumerate(model['groups']):
        sensor = factors[group[0][0]]
        assert all(factors[k]==sensor for k,_,_ in group)
        order.append(sensor)
        for state in range(8):
            # Starting from zero, apply the event carrying this factor once.
            value = int(bool(sensor & state))
            (bit,) = {((code>>value) & 1) ^ flip for _,code,flip in group}
            lookup[state] |= bit << j
    assert sorted(lookup.tolist()) == list(range(8))
    return np.array(order),lookup


def replay(seed, data, limit, bad, nearest):
    """Audit in physical coordinates. This interpreter never trains or calls run."""
    order,lookup = key(seed)
    v,a,t = data['truth'].transpose(2,0,1)
    truth = v*4 + a*2 + t
    base = truth.copy()
    if bad:
        base ^= np.arange(t.shape[1])[None,:] >= data['when'][:,None]
    masks,invert = np.array(wiring(seed)).T
    parity = np.array([n.bit_count()%2 for n in range(8)])
    n = len(base)
    diff = np.zeros(n,np.int64)
    votes = np.zeros((n,3),np.int64)
    trace = np.empty_like(base)
    edits = np.full(base.shape,-1,np.int8)
    # With only further taps, a corrected offset persists until another edit.
    for i in range(base.shape[1]):
        ids = data['sensors'][:,i]
        active = masks[ids]
        mismatch = (parity[(base[:,i]^diff)&active] ^ invert[ids]) != data['bits'][:,i]
        for j,bit in enumerate(order):
            votes[:,j] += ((active & bit)>0) * np.where(mismatch,1,-1)
        votes[votes<0] = 0
        ranks = np.sort(votes,axis=1)
        for row in np.flatnonzero((ranks[:,2]>=limit) & (ranks[:,2]>ranks[:,1])):
            j = int(votes[row].argmax())
            diff[row] ^= order[j]
            if nearest and int(diff[row]).bit_count() >= 2:
                diff[row] ^= 7
            edits[row,i] = j
            votes[row] = 0
        trace[:,i] = lookup[base[:,i]^diff]
    return trace,edits,trace==lookup[truth]


def verify(out):
    if not __debug__:
        raise ValueError('Run without -O')
    published = Path(__file__).with_name('recovery-results')
    for f in published.glob('*.json'):
        assert load(f) == load(out/f.name), f.name
    results = load(out/'recovery.json')
    for split in ('challenge','long'):
        timelines = {k:[] for k in ('original','nearest')}
        for seed in SEEDS:
            policy = load(out/f'{seed}.json')
            data = make_stream(seed,split)
            with np.load(out/f'{split}-{seed}.npz',allow_pickle=False) as saved:
                for variant in timelines:
                    for case in ('clean','damaged'):
                        name = variant+'_'+case
                        x,edits,ok = replay(seed,data,policy['threshold'],
                                            case=='damaged',variant=='nearest')
                        np.testing.assert_array_equal(x,saved[name])
                        np.testing.assert_array_equal(edits,saved[name+'_alarms'])
                        if case=='damaged':
                            timelines[variant].append(ok[np.arange(len(x))[:,None],
                                                         data['when'][:,None]+np.arange(48)])
                        else:
                            target = results[split]['worlds'][str(seed)]['scores'][variant]
                            assert (~ok.all(1)).sum() == target['clean_harmed']
        for variant,rows in timelines.items():
            ok = np.concatenate(rows)
            target = results[split]['totals'][variant]['recovered']
            assert ok.sum(0).tolist() == target['right'][1:]
            first = [int(row.argmax()+1) for row in ok if row.any()]
            stable = [int(1+max(np.flatnonzero(~row)+1,default=0)) for row in ok if row[-1]]
            assert np.bincount(first,minlength=49).tolist() == target['first']
            assert np.bincount(stable,minlength=49).tolist() == target['stable']
            print(split,variant,'verified all edits and states for',len(ok),'paired histories')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    verify(p.parse_args().out)
