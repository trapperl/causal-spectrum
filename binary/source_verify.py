"""Audit the recorded choices against physical sensor values and the saved model."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_world import table
from logic_rules import load
from recovery_verify import key
from sense_world import SEEDS
from source_train import DEFAULT,SCENARIOS
from source_world import DEVICES,sample


def audit(log,bank,normalized,assignment):
    """Rescore the votes by device group without calling the checking policy."""
    used = log>=0
    n = used.sum(1)
    assert np.all(n>=3) and np.all(used==(np.arange(log.shape[1])<n[:,None]))
    device = log//2
    np.testing.assert_array_equal(device[:,:3],bank['order'][:,:3])
    observed = np.take_along_axis(normalized,device,axis=1)
    np.testing.assert_array_equal(observed[used],log[used]%2)
    vote = np.where(used,2*(log%2)-1,0)
    label = np.array(assignment)[device]
    margin = np.zeros(len(log),int)
    for j in set(assignment):
        match = used & (label==j)
        assert not ((match[:,3:].any(1)) & (match.sum(1)>1)).any()
        margin += np.sign((vote*match).sum(1))
    raw = vote[:,:3].sum(1)
    return np.where(margin==0,raw,margin)>0,n-3


def verify(out):
    if not __debug__:
        raise RuntimeError('Run without -O')
    published = Path(__file__).with_name('source-results')
    for f in published.glob('*.json'):
        assert load(f)==load(out/f.name),f
    report = load(out/'sources.json')['scenarios']
    count = 0
    for scenario in SCENARIOS:
        totals = {k:Counter() for k in report[scenario]['metrics']}
        for seed in SEEDS:
            fit = load(out/f'{seed}.json')['groups']
            labels = fit[scenario]['verified']
            _,mapping = key(seed)
            with np.load(out/f'{scenario}-{seed}.npz',allow_pickle=False) as z:
                factors = z['factors']
                physical = factors@[4,2,1]
                correct = mapping[physical]
                np.testing.assert_array_equal(correct,z['true_code'])
                right = np.maximum(correct,mapping[7-physical])
                left = np.minimum(correct,mapping[7-physical])
                bank = sample(seed,factors,43,scenario)
                actual = table(seed)[physical[:,None],bank['sensor']]
                votes = (actual!=bank['bits']) ^ (correct==right)[:,None]
                first = z['first_code']==correct
                for mode,stat in totals.items():
                    if mode in ('naive','first','five'):
                        assignment = list(range(DEVICES))
                    elif mode=='unlabelled':
                        assignment = fit[scenario]['unlabelled']
                    elif mode=='frozen':
                        assignment = fit['shared']['verified']
                    elif mode=='shuffled':
                        assignment = np.random.default_rng([88103,seed]).permutation(labels)
                    else:
                        assignment = labels
                    choose,extra = audit(z[mode+'_log'],bank,votes,assignment)
                    code = np.where(choose,right,left)
                    np.testing.assert_array_equal(code,z[mode+'_code'])
                    ok = code==correct
                    stat.update(n=len(ok),first_right=int(first.sum()),right=int(ok.sum()),
                                caught=int((~first & ok).sum()),overturned=int((first & ~ok).sum()),
                                checked=int((extra>0).sum()),extra=int(extra.sum()))
                    count += int(extra.sum()+3*len(ok))
        for mode,stat in totals.items():
            assert dict(stat)==report[scenario]['metrics'][mode]['total'],(scenario,mode)
        print('Verified',scenario,len(totals),'policies')
    print('Replayed',count,'recorded device votes across paired conditions.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    verify(p.parse_args().out)
