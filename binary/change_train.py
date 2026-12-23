"""Fit the history dictionary, vote unit, change cost and abstention cutoff."""
import argparse
import json
from pathlib import Path

import numpy as np

from change_policy import catalogue,compare,decode,evidence,history
from change_world import pending,trajectory
from defer_policy import context
from sense_world import SEEDS

DEFAULT = Path(__file__).with_name('change-results')


def fit():
    tapes = []
    pooled = dict(group=[],device=[])
    for seed in SEEDS:
        d = pending(seed,'train',4,61)
        reports,tape,_,_ = trajectory(d,seed,71,train=True)
        tapes.append(tape)
        for unit,parts in pooled.items():
            parts.append(evidence(context(seed,unit),d['pair'],d['first'],reports))
    tapes = np.concatenate(tapes)
    book = catalogue(tapes)
    target = history(tapes)[0]
    fitted = {}
    for unit,parts in pooled.items():
        comp = compare(np.concatenate(parts),book)
        trials = []
        for penalty in range(13):
            r = decode(comp,dict(penalty=penalty,threshold=0))
            for threshold in range(13):
                admit = (r['gap']>threshold) & ~r['ambiguous']
                errors = int(((r['forced']!=target) & admit).sum())
                wait = int((~admit).sum())
                trials.append((100*errors+5*wait,errors,wait,penalty,threshold))
        cost,errors,wait,penalty,threshold = min(trials)
        fitted[unit] = dict(cost=cost,errors=errors,withheld=wait,
                            penalty=penalty,threshold=threshold)
    unit = min(fitted,key=lambda name:(fitted[name]['cost'],fitted[name]['errors']))
    return dict(book=book,n=len(tapes),unit=unit,fits=fitted,
                penalty=fitted[unit]['penalty'],threshold=fitted[unit]['threshold'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    out = p.parse_args().out
    policy = fit()
    out.mkdir(exist_ok=True,parents=True)
    (out/'policy.json').write_text(json.dumps(policy,sort_keys=True)+'\n')
    print(len(policy['book']),policy['n'],policy['unit'],policy['fits'])
