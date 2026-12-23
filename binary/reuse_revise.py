"""Try learning the remaining error after composition, without an exception template."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from discovery_equiv import difference,combine
from discovery_policy import ZERO,output
from discovery_revise import reopen
from reuse_bench import DEFAULT,draw,fresh
from reuse_world import SEEDS


class Limit(Exception):
    pass


def adapt(prior,read,screen,validation,budget):
    """Prior may be the frozen composition or an empty model."""
    log = []
    @lru_cache(None)
    def disagreement(w):
        if len(log)>=budget:
            raise Limit
        observed = read(w)
        log.append((w,observed))
        return observed ^ output(prior,w)
    try:
        delta = reopen(screen,disagreement,validation,cap=64)
    except Limit:
        delta = None
    # An abandoned search returns the original prior for forced forecasts.
    status = 'open' if delta is None else ('same' if delta==ZERO else 'changed')
    return dict(rule=combine(prior,delta or ZERO),patch=delta,status=status,queries=log)


def follow(t):
    seed,index = t['seed'],t['index']
    truth = t['target']
    prior = t['methods']['reuse']['rule']
    @lru_cache(None)
    def read(w):
        rng = draw(seed,index,w,11)
        return output(truth,w)^int(sum(rng.randrange(10)==0 for _ in range(21))>=11)
    # No audit outcomes, teacher counterexamples or test labels enter adapt.
    # Both learners see the same initial random screen and validation menu.
    rng = np.random.default_rng([88608,seed,index])
    used = set()
    screen = fresh(rng,used,12,30,128)
    validation = fresh(rng,used,38,54,48)
    results = dict(warm=adapt(prior,read,screen,validation,464),
                   cold=adapt(ZERO,read,screen,validation,512))
    for m in results.values():
        used.update(w for w,y in m['queries'])
    for m in t['methods'].values():
        used.update(tuple(w) for w,y in m['queries'])
    for name in ('validation','test','audit'):
        used.update(tuple(row[0]) for row in t[name])
    words = fresh(rng,used,65,88,128)
    test = [(w,output(truth,w)) for w in words]
    counts = {}
    for name,m in results.items():
        witness = difference(m['rule'],truth)
        right = sum(output(m['rule'],w)==y for w,y in test)
        old = sum(output(prior,w)==y for w,y in test)
        exact = witness is None
        ok = m['status']!='open'
        extra = len(m['queries'])
        initial = 48 if name=='warm' else 0
        counts[name] = dict(n=1,exact=int(exact),accepted=int(ok),accepted_exact=int(ok and exact),
            wrong_accept=int(ok and not exact),changed=int(m['status']=='changed'),
            changed_exact=int(m['status']=='changed' and exact),
            tests=len(test),correct=right,prior_correct=old,queries=extra+initial,
            readings=extra*21+initial*7)
        m.update(witness=witness,exact=exact,correct=right)
    return dict(seed=seed,index=index,family=t['family'],methods=results,test=test,counts=counts)


def run(out):
    totals = {}
    with gzip.GzipFile(filename=str(out/'revised.jsonl.gz'),mode='wb',mtime=0,
                       compresslevel=3) as dst:
        for seed in SEEDS:
            with gzip.open(out/f'traces-{seed}.jsonl.gz','rt') as source:
                for line in source:
                    t = json.loads(line)
                    if t['family'] not in ('near','pair','unrelated'):
                        continue
                    result = follow(t)
                    dst.write((json.dumps(result,separators=(',',':'))+'\n').encode())
                    for name,m in result['counts'].items():
                        totals.setdefault(t['family'],{}).setdefault(name,Counter()).update(m)
            print('completed',seed,flush=True)
    (out/'revision.json').write_text(json.dumps(totals,sort_keys=True,indent=2)+'\n')
    for family,methods in totals.items():
        for name,m in methods.items():
            print(family,name,dict(m))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    run(p.parse_args().out)
