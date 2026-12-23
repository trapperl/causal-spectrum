"""Independent audit in physical coordinates using the held-out simulation keys."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_train import DEFAULT
from evidence_world import paid, table
from logic_rules import load
from recovery_verify import key
from sense_world import SEEDS


def verify(out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    published = Path(__file__).with_name('evidence-results')
    for path in published.glob('*.json'):
        assert load(path) == load(out/path.name),path
    report = load(out/'evidence.json')['totals']
    totals = {name:Counter() for name in report}
    for seed in SEEDS:
        _,lookup = key(seed)
        physical = np.argsort(lookup)
        signals = table(seed)
        policy = load(out/f'{seed}.json')
        np.testing.assert_array_equal(np.array(policy['table'])[lookup],signals)
        with np.load(out/f'traces-{seed}.npz',allow_pickle=False) as z:
            twin = z['paired_panel']
            halves = np.split(twin,2)
            np.testing.assert_array_equal(*np.split(z['paired_memory'],2))
            left,right = np.split(z['paired_factors'],2)
            np.testing.assert_array_equal(left,1-right)
            for label,stat in totals.items():
                case,mode = label.split('_',1)
                paired = case in ('paired','new')
                group = case if paired else 'old'
                f = z['paired_factors' if paired else 'old_factors']
                actual = f @ [4,2,1]
                panel = z[group+'_panel'].copy()
                if mode=='panel_errors':
                    flip = np.random.default_rng([88021,seed]).integers(100,size=len(f))<10
                    rows,cols = np.where(panel[:,3:]>=0)
                    panel[rows,cols+3] ^= flip
                expected = paid(seed,f,21 if paired else 31,noise=0 if mode=='perfect' else 10,
                                stuck=mode.startswith('stuck'))
                prior = physical[z[('paired' if paired else case)+'_memory']]
                after = physical[z[label+'_after']]
                log = z[label+'_reads']
                known = z[label+'_answered']
                allowed = np.ones((len(f),8),bool)
                for j,values in enumerate(panel.T):
                    allowed &= (values<0)[:,None] | (values[:,None]==signals[:,j])
                sizes = allowed.sum(1)
                queries = log[:,0]>=0
                matches = allowed[np.arange(len(f)),prior]
                if mode!='panel_errors':
                    assert allowed[np.arange(len(f)),actual].all()
                if mode in ('active','high_loss','perfect','stuck','stuck_single'):
                    np.testing.assert_array_equal(queries,sizes>1)
                if label in ('paired_active','paired_empirical'):
                    same = (halves[0]==halves[1]).all(1)
                    np.testing.assert_array_equal(queries,np.tile(same,2))
                    a,b = np.split(log[:,0]//2,2)
                    np.testing.assert_array_equal(a[same],b[same])
                if label=='new_empirical':
                    assert not known.any()
                counts = np.zeros_like(panel,dtype=int)
                scores = np.zeros_like(allowed,dtype=int)
                for step,encoded in enumerate(log.T):
                    ids = np.flatnonzero(encoded>=0)
                    if step:
                        assert (log[ids,step-1]>=0).all()
                    sensor = encoded[ids]//2
                    bit = encoded[ids]%2
                    np.testing.assert_array_equal(bit,expected[ids,sensor,counts[ids,sensor]])
                    counts[ids,sensor] += 1
                    answers = signals[:,sensor].T
                    scores[ids] += answers==bit[:,None]
                    splits = (answers[allowed[ids]] if len(ids) else [])
                    if mode in ('active','high_loss','perfect','stuck','stuck_single') and len(ids):
                        choices = splits.reshape(-1,2)
                        assert (choices[:,0]!=choices[:,1]).all()
                np.testing.assert_array_equal(after[~known],prior[~known])
                if mode!='empirical':
                    scores[~allowed] = -1
                    winner = scores.argmax(1)
                    np.testing.assert_array_equal(after[known],winner[known])
                stat.update(n=len(f),correct=int((actual==after).sum()),asked=int(queries.sum()),
                            unresolved=int((~known).sum()),reads=int(counts.sum()),
                            damaged=int(((prior==actual)&(after!=actual)).sum()),
                            consistent_wrong=int(((prior!=actual)&matches).sum()),
                            consistent_wrong_fixed=int(((prior!=actual)&matches&(after==actual)).sum()))
    for label,counts in totals.items():
        for k,v in counts.items():
            assert report[label][k]==v,(label,k,v)
    print('Verified',len(totals),'conditions across',len(SEEDS),'worlds, including all',
          sum(row['reads'] for row in totals.values()),'additional readings.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    verify(p.parse_args().out)
