"""Learn when to keep previous discoveries, then test that decision on new worlds."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from discovery_equiv import difference
from discovery_policy import ZERO,output
from logic_rules import load
from reuse_bench import DEFAULT,BANK,TRIALS,draw,fresh,identity
from reuse_policy import Library,check
from reuse_revise import adapt
from reuse_world import target,SEEDS

NEW = (71,72,73,74,75)


def records(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            yield json.loads(line)


def select(rows):
    """Use past forecast successes, never the simulator's rule or task label."""
    scores = [sum(warm if errors<=k else cold for errors,warm,cold in rows)
              for k in range(-1,25)]
    # Prefer less reuse when its measured predictive value is tied.
    return scores.index(max(scores))-1,scores


def fit(out,blocked):
    prior = {}
    for seed in SEEDS:
        for t in records(out/f'traces-{seed}.jsonl.gz'):
            key = t['seed'],t['index'],t['family']
            prior[key] = t['methods']['reuse']['misses']
            if t['target'] is not None:
                blocked.add(identity(t['target']))
    rows = []
    for t in records(out/'revised.jsonl.gz'):
        errors = prior[t['seed'],t['index'],t['family']]
        warm,cold = (t['methods'][k]['correct'] for k in ('warm','cold'))
        rows.append((errors,warm,cold))
    return select(rows)


def fresh_tasks(blocked):
    for seed in NEW:
        for family in ('pair','unrelated'):
            accepted = i = 0
            while accepted<TRIALS:
                truth = target(family,seed,i)
                key = identity(truth)
                if len(key[1])>1 and key not in blocked:
                    if family=='pair':
                        twin = target('near',seed,i)
                        other = identity(twin)
                        if other in blocked or other==key:
                            i += 1
                            continue
                        blocked.add(other)
                        yield seed,i,'near',twin
                    blocked.add(key)
                    yield seed,i,family,truth
                    accepted += 1
                i += 1


def transfer(lib,limit,seed,index,family,truth):
    @lru_cache(None)
    def read(w,stream=1,n=7):
        rng = draw(seed,index,w,stream)
        return output(truth,w)^int(sum(rng.randrange(10)==0 for _ in range(n))>n//2)
    order = np.random.default_rng([88605,seed,index]).permutation(len(lib.pool))
    candidate = lib.choose(read,order)
    used = {w for w,y in candidate['queries']}
    valid = [(w,read(w)) for w in fresh(np.random.default_rng([88606,seed,index]),used,16,22,24)]
    misses = check(candidate['rule'],valid)
    decision = 'warm' if misses<=limit else 'cold'
    # Freeze the choice before collecting any follow-up data. Also run the
    # alternative on a separate copy so we can compare fixed policies.
    rng = np.random.default_rng([88608,seed,index])
    screen = fresh(rng,used,12,30,128)
    validation = fresh(rng,used,38,54,48)
    methods = {}
    for name in ('warm','cold'):
        prior = candidate['rule'] if name=='warm' else ZERO
        methods[name] = adapt(prior,lambda w:read(w,11,21),screen,validation,464)
        used.update(w for w,y in methods[name]['queries'])
    held = fresh(rng,used,65,88,128)
    test = [(w,output(truth,w)) for w in held]
    counts = {}
    for name,m in methods.items():
        correct = sum(y==output(m['rule'],w) for w,y in test)
        exact = difference(m['rule'],truth) is None
        accepted = m['status']!='open'
        n = len(m['queries'])
        counts[name] = dict(n=1,warm=int(name=='warm'),correct=correct,tests=len(test),
            exact=int(exact),accepted=int(accepted),accepted_exact=int(accepted and exact),
            wrong_accept=int(accepted and not exact),queries=48+n,readings=48*7+n*21)
    counts['learned'] = counts[decision]
    return dict(seed=seed,index=index,family=family,target=truth,candidate=candidate,
                validation=valid,misses=misses,decision=decision,methods=methods,
                test=test,counts=counts)


def run(out):
    bank = load(BANK)
    lib = Library(bank)
    blocked = {identity(e['rule']) for e in bank['entries']}
    blocked |= {(a,tuple(1-b for b in bits)) for a,bits in blocked}
    cutoff,scores = fit(out,blocked)
    print('selected cutoff',cutoff,flush=True)
    totals = {}
    with gzip.GzipFile(filename=str(out/'routing.jsonl.gz'),mode='wb',mtime=0,
                       compresslevel=3) as dst:
        for task in fresh_tasks(blocked):
            t = transfer(lib,cutoff,*task)
            dst.write((json.dumps(t,separators=(',',':'))+'\n').encode())
            for family in (t['family'],'all'):
                for name,m in t['counts'].items():
                    totals.setdefault(family,{}).setdefault(name,Counter()).update(m)
    (out/'routing.json').write_text(json.dumps(dict(cutoff=cutoff,training_scores=scores,
                                        totals=totals),sort_keys=True,indent=2)+'\n')
    for family,methods in totals.items():
        print(family,methods['learned'])
    print('fixed',totals['all']['warm'],totals['all']['cold'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    run(p.parse_args().out)
