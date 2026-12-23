"""Separate follow-up after observing the first experiment's delayed failure."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from discovery_bench import DEFAULT,physical_models,words
from discovery_equiv import combine,difference
from discovery_policy import ACTIONS,ZERO,output
from logic_rules import load
from probe_policy import Planner
from sense_world import SEEDS
from source_train import previous


def reopen(surprises,ask,validation,cap=32):
    """ask returns the observed mismatch with the frozen prediction after reset.

    Use suffixes of the first failing prefix as possible separating contexts.
    There is no clock, delay value or step-function candidate in this learner.
    """
    columns = [()]
    rule = ZERO
    for _ in range(cap):
        missed = next((w for w in surprises if output(rule,w)!=ask(w)),None)
        if missed is None:
            break
        stop = next(i for i in range(len(missed)+1)
                    if output(rule,missed[:i])!=ask(missed[:i]))
        before = len(columns)
        for i in range(stop):
            suffix = missed[i:stop]
            if suffix not in columns:
                columns.append(suffix)
        if len(columns)==before:
            return None
        def row(prefix):
            return tuple(ask(prefix+c) for c in columns)
        access = [()]
        index = {row(()):0}
        edges = []
        for w in access:
            dest = []
            for a in ACTIONS:
                r = row(w+(a,))
                if r not in index:
                    if len(access)>=cap:
                        return None
                    index[r] = len(access)
                    access.append(w+(a,))
                dest.append(index[r])
            edges.append(dest)
        rule = dict(next=edges,out=[ask(w) for w in access])
    if rule==ZERO:
        return ZERO
    # Demand independent support before accepting a revision.
    misses = sum(ask(w)!=output(rule,w) for w in validation)
    return rule if misses<=3 else None


def trial(record,family,old,planner):
    seed,index = record['seed'],record['index']
    pred = old[record['model']['best_old']]
    def prior(w):
        actions = [record['menu'][a] for a in w]
        prediction = planner.predict_word(record['start'],record['gate'],actions)
        value = prediction[record['model']['best_old']]
        assert value==output(pred,w)
        return value
    true_base = old[record['base']]
    if family=='varied':
        delay = int(np.random.default_rng([88532,seed,index]).integers(18,30))
        latent = dict(next=[[min(delay,j+1)]*3 for j in range(delay+1)],out=[0]*delay+[1])
    else:
        latent = record['box']
    truth = None if latent is None else combine(true_base,latent)
    arbitrary = np.random.default_rng([88533,seed,index])
    @lru_cache(None)
    def clean(w):
        return int(arbitrary.integers(2)) if truth is None else output(truth,w)
    rng = np.random.default_rng([88534,seed,index])
    log = []
    @lru_cache(None)
    def ask(w):
        y = clean(w)
        count = int(((rng.integers(100,size=21)<10)^y).sum())
        log.append((w,count))
        return int(count>10)^prior(w)
    screen = words(np.random.default_rng([88535,seed,index]),12,20,47)
    validation = words(np.random.default_rng([88536,seed,index]),48,32,52)
    # The control with unstructured answers has no accepted initial rule.
    # Reopen from its forced old fallback, as in the original benchmark.
    rule = reopen(screen,ask,validation)
    status = 'open' if rule is None else ('kept' if rule==ZERO else 'revised')
    proposed = combine(pred,rule or ZERO)
    held = words(np.random.default_rng([88537,seed,index]),128,1,90)
    # Avoid overlap even when the graph search examined many short prefixes.
    asked = {w for w,_ in log}
    asked.update(tuple(row[0]) for section in ('queries','validation','test')
                 for row in record[section])
    held = list(dict.fromkeys(w for w in held if w not in asked))
    tests = [(w,clean(w),prior(w),prior(w)^output(rule or ZERO,w)) for w in held]
    exact = None if truth is None else difference(truth,proposed) is None
    metrics = dict(n=1,exact=int(exact is True),queries=len(log),
                   states=len((rule or ZERO)['out']),tests=len(tests),
                   before=sum(y==a for w,y,a,b in tests),
                   after=sum(y==b for w,y,a,b in tests))
    for k in ('open','kept','revised'):
        metrics[k] = int(status==k)
    return dict(seed=seed,index=index,family=family,base=record['base'],prior=record['model']['best_old'],
                rule=rule,status=status,box=latent,log=log,test=tests,exact=exact,metrics=metrics)


def run(out):
    ops = load(Path(__file__).with_name('probe-results')/'operators.json')
    totals = {}
    with gzip.GzipFile(filename=str(out/'revision.jsonl.gz'),mode='wb',mtime=0,
                       compresslevel=3) as stream:
        for seed in SEEDS:
            planner = Planner(ops[str(seed)],previous(seed)['table'])
            with gzip.open(out/f'traces-{seed}.jsonl.gz','rt') as source:
                for line in source:
                    rec = json.loads(line)
                    name = rec['family']
                    if name not in ('delayed','known','random_bits'):
                        continue
                    old = physical_models(seed,rec['start'],rec['gate'],rec['menu'])
                    for family in (('delayed','varied') if name=='delayed' else (name,)):
                        t = trial(rec,family,old,planner)
                        totals.setdefault(family,Counter()).update(t['metrics'])
                        stream.write((json.dumps(t,separators=(',',':'))+'\n').encode())
    (out/'revision.json').write_text(json.dumps(totals,sort_keys=True,indent=2)+'\n')
    for name,row in totals.items():
        print(name,dict(row))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    run(p.parse_args().out)
