"""Test the same hidden episodes under alternative second-look policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from logic_rules import load
from recovery_model import codes
from recovery_train import checkpoint
from sense_memory import readout,remember
from sense_world import SEEDS,channels,make,targets
from source_groups import co_membership_score
from source_policy import replay
from source_train import DEFAULT,SCENARIOS,previous
from source_world import DEVICES,groups,sample

REPEATS = 10


def data(seed):
    model = checkpoint(seed)
    x,f,_ = make(seed,'long')
    intact = remember(model,x)
    return np.tile(f,(REPEATS,1)),np.tile(intact,(REPEATS,1))


def footprint(seed,name):
    # Infer the ground truth separately for evaluation by toggling each hidden
    # upstream bit, holding the chosen gate, fact and local error fixed.
    f = np.array([[i>>2,(i>>1)&1,i&1] for i in range(8)],np.uint8)
    base = sample(seed,f,45,name)
    count = {'independent':DEVICES,'global':1}.get(name,len(set(groups(seed))))
    affected = []
    for j in range(count):
        trial = sample(seed,f,45,name,flip_group=j)
        for k in ('panel','sensor','order'):
            np.testing.assert_array_equal(trial[k],base[k])
        changed = trial['bits'] != base['bits']
        assert (changed==changed[:1]).all()
        affected.append(changed[0])
    matrix = np.array(affected)
    assert (matrix.sum(0)==1).all() and matrix.any(1).all()
    return matrix.argmax(0).tolist()


def counts(initial,ok,extra,mask):
    return dict(n=int(mask.sum()),first_right=int((initial & mask).sum()),
                right=int((ok & mask).sum()),caught=int((~initial & ok & mask).sum()),
                overturned=int((initial & ~ok & mask).sum()),
                checked=int(((extra>0)&mask).sum()),extra=int(extra[mask].sum()))


def evaluate(seed,name,fit,f,intact,model,lookup):
    bank = sample(seed,f,43,name)
    hidden = footprint(seed,name)
    assignment = fit['groups'][name]
    verified = assignment['verified']
    independent = list(range(DEVICES))
    old = fit['groups']['shared']['verified']
    variants = dict(first=(independent,'first',100),five=(independent,'five',100),
                    naive=(independent,'both',100),uncertain=(verified,'uncertain',100),
                    both=(verified,'both',100),unlabelled=(assignment['unlabelled'],'both',100),
                    always=(verified,'always',100))
    if name=='shared':
        random = np.random.default_rng([88103,seed]).permutation(verified).tolist()
        variants.update(frugal=(verified,'both',40),cautious=(verified,'both',1000),
                        shuffled=(random,'both',100))
    if name=='rewired':
        variants['frozen'] = (old,'both',100)

    truth = codes(model,intact)
    predicted,archive = {}, {}
    for label,(mapping,mode,loss) in variants.items():
        # No score, clean state or simulator wiring enters the inference function.
        output,log = replay(lookup['table'],mapping,bank,fit['reliability'],loss,mode)
        predicted[label] = output,log
        archive[label+'_code'] = output
        archive[label+'_log'] = log
    initial = predicted['first'][0]==truth
    first_log = predicted['first'][1][:,:3]
    agree = (first_log%2==first_log[:,0:1]%2).all(1)
    causes = np.sort(np.array(hidden)[bank['order'][:,:3]],axis=1)
    support = (causes[:,1:]!=causes[:,:-1]).sum(1)+1
    masks = dict(total=np.ones(len(f),bool),split=~agree,unanimous=agree)
    for i in range(1,4):
        masks['unanimous_'+str(i)] = agree & (support==i)
    archive.update(true_code=truth,upstream=np.array(hidden),factors=f)
    # Reinsert full state into the previous model for another 16 ordinary taps.
    rng = np.random.default_rng([88104,seed])
    extra_events = np.zeros((len(f),16,9),np.uint8)
    touch = channels(seed)['touch']
    extra_events[:,:,touch] = rng.integers(1,3,size=(len(f),16,3),dtype=np.uint8)
    future = f.copy()
    future[:,2] ^= ((extra_events[:,:,touch[0]]==2).sum(1)%2).astype(np.uint8)
    target = targets(future)
    metrics = {}
    memory = np.array(lookup['memory'],np.uint8)
    np.testing.assert_array_equal(memory[truth],intact)
    for label,(answer,log) in predicted.items():
        np.testing.assert_array_equal(log[:,:3],first_log)
        ok = (memory[answer]==intact).all(1)
        extra = (log[:,3:]>=0).sum(1)
        metrics[label] = {k:counts(initial,ok,extra,rows) for k,rows in masks.items()}
        later = remember(model,extra_events,memory[answer])
        metrics[label]['both_after_16'] = int((readout(model,later)==target).all(1).sum())
        metrics[label]['extra_counts'] = np.bincount(extra,minlength=5).tolist()
    # The two loops must give the same result on initially split votes.
    np.testing.assert_array_equal(predicted['both'][1][~agree],predicted['uncertain'][1][~agree])
    discovery = {k:co_membership_score(v,hidden) for k,v in assignment.items()}
    return dict(metrics=metrics,discovery=discovery),archive


def merge(total,part):
    for k,v in part.items():
        if isinstance(v,dict):
            merge(total.setdefault(k,{}),v)
        elif isinstance(v,list):
            total[k] = (np.array(total.get(k,0))+v).tolist()
        else:
            total[k] = total.get(k,0)+v


def job(args):
    seed,out = args
    model, lookup = checkpoint(seed),previous(seed)
    fit = load(out/f'{seed}.json')
    f,intact = data(seed)
    results = {}
    for name in SCENARIOS:
        results[name],archive = evaluate(seed,name,fit,f,intact,model,lookup)
        np.savez_compressed(out/f'{name}-{seed}.npz',**archive)
    print('Finished',seed,flush=True)
    return results


def bench(out,workers):
    totals,worlds = {},{}
    with ProcessPoolExecutor(workers) as pool:
        for seed,result in zip(SEEDS,pool.map(job,[(s,out) for s in SEEDS])):
            merge(totals,result)
            worlds[seed] = {name:dict(discovery=d['discovery'],totals={
                k:v['total'] for k,v in d['metrics'].items()}) for name,d in result.items()}
    report = dict(scenarios=totals,worlds=worlds,repeats=REPEATS)
    (out/'sources.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    for name,stats in totals.items():
        print(name,stats['discovery'])
        for k,v in stats['metrics'].items():
            print(k,v['total'])
        if name=='shared':
            print('Breakdown',stats['metrics']['both'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=2)
    args = p.parse_args()
    bench(args.out,args.workers)
