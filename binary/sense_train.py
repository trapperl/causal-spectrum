"""Only final outcome pairs supervise memory selection and the output rules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from logic_rules import save
from sense_bytes import describe, encode
from sense_memory import LAST, train
from sense_world import SEEDS, channels, make, make_raw, targets


def fit_seed(job):
    seed, out = job
    rng = np.random.default_rng([87811, seed])
    events, factors, groups = make(seed, 'train')
    y = targets(factors)
    # No channel tags, hidden factors, matched-group IDs or switches go into train.
    full = train(events, y)
    models = {'full':full, 'last':train(events,y,codes=(LAST,),mode='robust'),
              'present':train(events[:,-1:],y,mode='robust'),
              'two':train(events,y,width=2,mode='robust'),
              'shuffled':train(events,rng.permutation(y),mode='robust')}
    # One episode per context instead of all eight matched outcomes.
    subset = [rng.choice(np.flatnonzero(groups==g)) for g in np.unique(groups)]
    models['unpaired'] = train(events[subset],y[subset])
    # Train each omission from scratch to give the remaining inputs a fair test.
    for sense, columns in channels(seed).items():
        allow = sorted(set(range(events.shape[2])) - set(columns))
        models['no_'+sense] = train(events, y, allowed=allow, mode='robust')
    raw, hidden, order = make_raw(seed, 'train')
    assert np.array_equal(factors,hidden) and np.array_equal(groups,order)
    fronts = {}
    for name, pairs in [('bytes',True), ('individual',False)]:
        front = describe(raw,pairs=pairs)
        z = encode(front,raw)
        fronts[name] = front
        models[name] = train(z,y,mode='exact' if pairs else 'robust')
    save(out/f'{seed}.json',dict(models=models,fronts=fronts))
    print('Fitted world',seed,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/senses'))
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(fit_seed,[(s,args.out) for s in SEEDS]))
