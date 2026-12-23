"""Follow-up after last-contact failure, with train-only candidate sensor grouping."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from logic_rules import load, save
from sense_bench import add, metrics
from sense_bytes import describe, encode, unpack
from sense_memory import predict, train, programs
from sense_transfer import changed
from sense_world import SEEDS, make, make_raw, raw_layout, targets

FRESH = tuple(range(801,811))


def propose(samples, front):
    """Two activity patterns can be alternatives if they never coincide.

    Also require that both can fire at the same frame number across episodes.
    This excludes sources from different time periods.
    """
    active, _ = unpack(samples)
    pairs = []
    for a,b in combinations(front['clusters'], 2):
        i,j = a[0], b[0]
        left, right = active[:,:,i], active[:,:,j]
        if (left.any(0) & right.any(0)).any() and not (left & right).any():
            pairs.append([i,j])
    return pairs


def joined(samples, front, pairs):
    base = encode(front,samples)
    if not pairs:
        return base
    active,_ = unpack(samples)
    left, right = np.array(pairs, dtype=int).T
    a,b = active[:,:,left], active[:,:,right]
    events = np.where(a ^ b, 1 + b, 0).astype(np.uint8)
    return np.concatenate([base, events], axis=2)


def experiment(job):
    out, seed = job
    x,factors,_ = make(seed,'train')
    sample,_,_ = make_raw(seed,'train')
    front = describe(sample)
    pairs = propose(sample,front)
    a = encode(front,sample)
    b = joined(sample,front,pairs)
    altered = changed(seed,x)
    if seed in SEEDS:
        original = load(out/f'reversed-{seed}.json')['bytes']
    else:
        original = train(a, altered)
    models = dict(original_reverse=original, enhanced_reverse=train(b,altered),
                  original_approx=train(a,altered,mode='robust'),
                  enhanced_approx=train(b,altered,mode='robust'),
                  enhanced_standard=train(b,targets(factors)))
    file = out/f'exclusive-{seed}.json'
    save(file,dict(models=models,front=front,pairs=pairs))
    trained = load(file)
    q,h,_ = make(seed,'challenge')
    test,_,_ = make_raw(seed,'challenge')
    base = encode(trained['front'],test)
    extra = joined(test,trained['front'],trained['pairs'])
    pred = {name:predict(model,base if name.startswith('original_') else extra)
            for name,model in trained['models'].items()}
    truth = changed(seed,q)
    scores = {name:metrics(targets(h) if name=='enhanced_standard' else truth, p)
              for name,p in pred.items()}
    # Evaluation only. No sensor identity is used to form pairs or fit tables.
    layout = raw_layout(seed)
    detail = dict(pairs=len(pairs), same_source=sum(layout[i]==layout[j] for i,j in pairs),
                  used_pairs=len({i for i,_ in programs(models['enhanced_reverse']) if i>=a.shape[-1]}))
    print('Grouping',seed,detail,scores['enhanced_reverse']['both_correct'],flush=True)
    return scores, detail


def run(out, workers):
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        for group, seeds in [('development',SEEDS),('fresh',FRESH)]:
            totals, per_seed = {}, {}
            for seed, (scores,detail) in zip(seeds,pool.map(experiment,[(out,s) for s in seeds])):
                add(totals,scores)
                per_seed[str(seed)] = dict(scores=scores,grouping=detail)
            print(group,totals,flush=True)
            results[group] = dict(totals=totals,worlds=per_seed)
    save(out/'exclusive.json',results)
    return results


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/senses'))
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    run(args.out,args.workers)
