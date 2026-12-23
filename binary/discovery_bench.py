"""Generate blind probe readings, freeze proposed rules, then score their behavior."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from discovery_box import FAMILIES,box
from discovery_equiv import combine,difference,size
from discovery_policy import forecasts,learn,output
from evidence_world import table
from logic_rules import load
from probe_cases import cases
from probe_policy import Planner
from probe_world import menus,physical_moves
from recovery_verify import key
from sense_world import SEEDS
from source_train import previous

DEFAULT = Path(__file__).with_name('discovery-results')
GROUPS = FAMILIES+('random_machine','known','random_bits','delayed')
CONTEXTS = 24


def hidden(family,seed,index):
    if family in FAMILIES:
        return box(family,seed,index)
    if family=='random_bits':
        return None
    if family=='known':
        return dict(next=[[0,0,0]],out=[0],description='No additional mechanism.')
    if family=='delayed':
        return dict(next=[[min(17,s+1)]*3 for s in range(18)],out=[0]*17+[1],
                    description='Reverse the answer after 17 or more actions.')
    if family!='random_machine':
        raise ValueError('Unknown simulator')
    # No filtering for reachability, distinguishability or fit quality.
    rng = np.random.default_rng([88512,seed,index])
    n = int(rng.integers(2,8))
    return dict(next=rng.integers(n,size=(n,3)).tolist(),
                out=[0]+rng.integers(2,size=n-1).tolist(),
                description='Randomly drawn transitions and state outputs.')


def physical_models(seed,start,gate,menu):
    """Build the three old behaviors in physical coordinates for simulation."""
    x = int(np.argsort(key(seed)[1])[start])
    sensors = table(seed)[:,gate].tolist()
    moves = physical_moves(seed)[menu].tolist()
    models = []
    for cause in range(3):
        states = [x if cause==0 else 7-x]
        edges,labels = [],[]
        for s in states:
            labels.append(sensors[7-s if cause==2 else s]^int(cause==1))
            row = []
            for op in moves:
                v = op[s]
                if v not in states:
                    states.append(v)
                row.append(states.index(v))
            edges.append(row)
        models.append(dict(next=edges,out=labels))
    return models


def words(rng,count,low,high):
    lengths = rng.integers(low,high+1,size=count)
    symbols = rng.integers(3,size=(count,high)).tolist()
    return [tuple(w[:n]) for w,n in zip(symbols,lengths)]


def trial(seed,index,family,planner,start,gate,menu):
    latent = hidden(family,seed,index)
    base = (seed+index)%3
    original = physical_models(seed,start,gate,menu)
    group = GROUPS.index(family)
    # Separate random streams. Extra queries do not shift validation or final tests.
    validation = words(np.random.default_rng([88513,seed,index]),96,13,16)
    held = words(np.random.default_rng([88514,seed,index]),128,23,42)
    arbitrary = np.random.default_rng([88515,seed,index,group])
    errors = np.random.default_rng([88516,seed,index])
    validation_errors = np.random.default_rng([88517,seed,index])
    @lru_cache(None)
    def clean(w):
        residual = (output(latent,w) if latent is not None else int(arbitrary.integers(2)))
        return output(original[base],w)^residual
    @lru_cache(None)
    def old(w):
        return planner.predict_word(start,gate,[menu[a] for a in w])
    queries = []
    def ask(w):
        y = clean(w)
        reads = (errors.integers(100,size=11)<10)^y
        queries.append((w,int(reads.sum())))
        return reads.tolist()
    valid = [(w,int(((validation_errors.integers(100,size=5)<10)^clean(w)).sum()))
             for w in validation]
    # Only the three old predictors and permitted noisy observations cross here.
    model,votes = learn(old,ask,[(w,int(ones>=3)) for w,ones in valid])
    # The model is fixed before any evaluation labels or graph checks are used.
    predictions = [forecasts(old,model,votes,w) for w in held]
    tests = [(w,clean(w),pred) for w,pred in zip(held,predictions)]
    correct = [sum(pred[j]==y for w,y,pred in tests) for j in range(4)]
    metrics = dict(n=1,tests=len(tests),queries=len(queries),
                   old_correct=correct[0],signature_correct=correct[1],short_correct=correct[2],
                   chosen_correct=correct[3])
    for status in ('new','old','open'):
        metrics[status] = int(model['status']==status)
    exact = novel = witness = minimum = None
    if latent is not None:
        truth = combine(original[base],latent)
        proposed = combine(original[model['base']],model['rule'])
        if model['status']=='open':
            proposed = original[model['best_old']]
        witness = difference(truth,proposed)
        exact = witness is None
        novel = all(difference(truth,other) is not None for other in original)
        minimum = size(latent)
    metrics.update(exact=int(exact is True),novel=int(novel is True),
                   new_exact=int(exact is True and novel and model['status']=='new'),
                   min_size_recovered=int(minimum is not None and model['status']=='new'
                                          and len(model['rule']['out'])==minimum),
                   new_on_known=int(novel is False and model['status']=='new'),
                   all_tests_but_inexact=int(correct[3]==len(tests) and exact is False))
    return dict(seed=seed,index=index,family=family,start=start,gate=gate,menu=menu,
                base=base,box=latent,queries=queries,validation=valid,test=tests,model=model,
                exact=exact,novel=novel,witness=witness,minimum=minimum,metrics=metrics)


def benchmark(out):
    out.mkdir(parents=True,exist_ok=True)
    ops = load(Path(__file__).with_name('probe-results')/'operators.json')
    totals,worlds = {},{}
    for seed in SEEDS:
        planner = Planner(ops[str(seed)],previous(seed)['table'])
        data = cases(seed)
        n = len(data['rows'])
        menu = menus(seed,n)
        anchor = np.random.default_rng([88405,seed]).integers(9,12,size=n)
        selected = np.random.default_rng([88518,seed]).choice(n,CONTEXTS,replace=False)
        world = {}
        with gzip.GzipFile(filename=str(out/f'traces-{seed}.jsonl.gz'),mode='wb',
                           compresslevel=4,mtime=0) as stream:
            for index,i in enumerate(selected):
                # Copy a previous context into a resettable system. The prior
                # estimate now defines a known experimental starting condition.
                start,gate = int(data['apparent'][i]),int(data['gate'][i])
                actions = menu[i,:2].tolist()+[int(anchor[i])]
                for family in GROUPS:
                    t = trial(seed,index,family,planner,start,gate,actions)
                    t['row'] = int(data['rows'][i])
                    stream.write((json.dumps(t,separators=(',',':'))+'\n').encode())
                    world.setdefault(family,Counter()).update(t['metrics'])
                    totals.setdefault(family,Counter()).update(t['metrics'])
        worlds[seed] = world
        print('completed',seed,flush=True)
    (out/'discovery.json').write_text(json.dumps(dict(totals=totals,worlds=worlds),
                                                 indent=2,sort_keys=True)+'\n')
    for family,counts in totals.items():
        print(family,dict(counts))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    benchmark(p.parse_args().out)
