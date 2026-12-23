"""Reconstruct pending and delayed decisions from physical states and source wiring."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from defer_late import devices,late_packets
from defer_train import DEFAULT
from defer_world import stream
from evidence_world import table
from logic_rules import load
from recovery_verify import key
from sense_world import SEEDS
from source_world import groups


def check(seed,mode,out,policy):
    data = stream(seed,mode=mode)
    f = data['factors']
    physical = f @ [4,2,1]
    _,mapping = key(seed)
    truth = mapping[physical].astype(int)
    other = mapping[7-physical].astype(int)
    pair = np.sort(np.stack([truth,other],axis=1),axis=1)
    response = table(seed)
    labels = np.array(groups(seed) if mode=='shared' else [0]*12)
    n = len(f)
    # A positive vote here favors the physical truth regardless of code order.
    def sign(reports):
        _,sensor,value = reports.T
        actual = response[physical,sensor]
        reverse = response[7-physical,sensor]
        return np.where(actual==reverse,0,np.where(actual==value,1,-1))
    votes = np.stack([sign(x) for x in data['initial'].transpose(1,0,2)],axis=1)
    ids = labels[data['initial'][:,:,0]]
    seen = np.zeros((n,10),bool)
    margin = np.zeros(n,int)
    for j in np.unique(labels):
        seen[:,j] = (ids==j).any(1)
        margin += np.sign(np.where(ids==j,votes,0).sum(1))
    first = np.where(votes.sum(1)>0,truth,other)
    tick = np.where(abs(margin)>=policy['start'],0,-1)
    visit = np.zeros((n,24),bool)
    rows = np.arange(n)
    prefix = 'main' if mode=='shared' else 'global'
    queue = 'pending' if mode=='shared' else 'global-open'
    with np.load(out/f'traces-{seed}.npz',allow_pickle=False) as traces:
        handles = traces['episode']
        with np.load(out/f'{queue}-{seed}.npz',allow_pickle=False) as q:
            assert set(q.files)=={'ids','pair','margin','seen'}
            wait = tick<0
            np.testing.assert_array_equal(q['ids'],handles[wait])
            np.testing.assert_array_equal(q['pair'],pair[wait])
            np.testing.assert_array_equal(q['margin'],np.where(truth>other,margin,-margin)[wait])
        for t,report in enumerate(data['mix'].transpose(1,0,2)):
            group = labels[report[:,0]]
            delta = sign(report)
            accept = (tick<0) & (delta!=0) & ~seen[rows,group]
            seen[rows[accept],group[accept]] = True
            margin[accept] += delta[accept]
            visit[:,t] = accept
            tick[accept & (abs(margin)>=policy['later'])] = t+1
        choice = np.where(tick<0,-1,np.where(margin>0,truth,other))
        for name,values in [('first',first),('visits',visit),('answer',choice),('when',tick)]:
            np.testing.assert_array_equal(traces[prefix+'_'+name],values)
    waiting = np.flatnonzero(tick<0)
    # Relays have already been represented. Independent sources have a separate
    # bank of group IDs. Recompute each subsequent vote from true sensor values.
    follow = late_packets(seed,data,waiting)
    inverse = {d:i for i,d in enumerate(devices(seed))}
    total = {}
    with np.load(out/f'late-{mode}-{seed}.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ids'],handles[waiting])
        np.testing.assert_array_equal(saved['truth'],truth[waiting])
        for name,packets in follow.items():
            used = seen[waiting].copy()
            state = margin[waiting].copy()
            when = np.full(len(waiting),-1,int)
            correct = physical[waiting]
            for t,(dev,g,b) in enumerate(packets.transpose(1,2,0)):
                origin = np.array([inverse[i] for i in dev])
                parent = np.where(origin<12,labels[origin%12],
                                  5+np.array(groups(seed))[origin%12])
                delta = np.where(response[correct,g]==b,1,-1)
                take = (when<0) & ~used[np.arange(len(used)),parent]
                np.testing.assert_array_equal(take,saved[name+'_visits'][:,t])
                used[np.flatnonzero(take),parent[take]] = True
                state[take] += delta[take]
                when[take & (abs(state)>=policy['later'])] = t+1
            pred = np.where(when<0,-1,np.where(state>0,truth[waiting],other[waiting]))
            np.testing.assert_array_equal(when,saved[name+'_when'])
            np.testing.assert_array_equal(pred,saved[name+'_answer'])
            total[name] = Counter(n=len(waiting),answered=int((when>=0).sum()),
                                  correct=int((pred==truth[waiting]).sum()))
    return total


def verify(out):
    if not __debug__:
        raise ValueError('Run with assertions enabled')
    for ref in Path(__file__).with_name('defer-results').glob('*.json'):
        assert load(ref)==load(out/ref.name),ref.name
    policy = load(out/'policies.json')['policies']['main']
    assert policy['unit']=='group' and policy['gate']==1
    for mode in ('shared','global'):
        totals = dict(relays=Counter(),independent=Counter())
        for seed in SEEDS:
            result = check(seed,mode,out,policy)
            for name in totals:
                totals[name].update(result[name])
        report = load(out/'late.json')[mode]['total']
        for name in totals:
            for k,v in totals[name].items():
                assert report[name][k]==v
        print(mode,totals)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    verify(p.parse_args().out)
