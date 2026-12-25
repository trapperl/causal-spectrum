"""Train and select transformer rankers on CPU. Never reads contest examples."""
import argparse
import json
import math
from pathlib import Path
import resource
from time import process_time, perf_counter

import numpy as np

import duel_transformer as net
from duel_data import TRAIN, VALID

STARTS = (211, 419, 827)
RESULTS = Path(__file__).resolve().parents[1]/'results/spectrum/duel'
CONFIGS = {'small':(32,2), 'deep':(48,3)}
EPOCHS = 5


def load(path, start, count):
    data = np.load(path)
    if set(data['world']) != set(range(start, start+count)):
        raise ValueError('Unexpected examples or incomplete world set')
    boundaries = np.cumsum(data['size'])[:-1]
    return list(zip(np.split(data['x'], boundaries),np.split(data['y'], boundaries),strict=True))


def batches(data, rng=None):
    # Train with negatives subsampled without replacement. Validate on every candidate.
    order = rng.permutation(len(data)) if rng is not None else np.arange(len(data))
    for offset in range(0, len(order), 32):
        group = [data[i] for i in order[offset:offset+32]]
        n = 24 if rng is not None else max(len(x) for x,y in group)
        x = np.zeros((len(group),n,32),'f')
        labels = np.zeros(x.shape[:2], bool)
        valid = np.zeros_like(labels)
        for i,(a,b) in enumerate(group):
            if len(a)>n:
                # Include at least one valid continuation even with many negatives.
                which = rng.permutation(len(a))[:n]
                if not b[which].any():
                    which[0] = rng.choice(np.flatnonzero(b))
                a,b = a[which],b[which]
            x[i,:len(a)],labels[i,:len(a)],valid[i,:len(a)] = a,b,True
        yield x,valid,labels


def evaluate(p, validation):
    nll, hits, retained = [], [], []
    for x, valid, y in batches(validation):
        logits = net.forward(p,x,valid)
        mass = (net.softmax(logits)*y).sum(1)
        nll.extend(-np.log(mass+1e-25))
        best = np.where(y, logits, -np.inf).max(1)
        ahead = (logits>best[:,None]).sum(1)
        hits.extend(ahead == 0)
        retained.extend(ahead < valid.sum(1)//2)
    return dict(groups=len(hits), nll=float(np.mean(nll)),
                first=int(sum(hits)), kept_half=int(sum(retained)))


def fit(directory, config, seed):
    before, clock = process_time(), perf_counter()
    data = load(directory/'train.npz', TRAIN, 384)
    validation = load(directory/'valid.npz', VALID, 48)
    p = net.initialize(seed,*CONFIGS[config])
    rng = np.random.default_rng(seed+1)
    m = {k: np.zeros_like(a) for k,a in p.items()}
    v = {k: np.zeros_like(a) for k,a in p.items()}
    nsteps = EPOCHS*math.ceil(len(data)/32)
    log = [evaluate(p, validation)]
    best = np.inf
    step = 0
    for epoch in range(1,EPOCHS+1):
        losses = []
        for x, valid, y in batches(data,rng):
            step += 1
            loss,g = net.objective(p,x,valid,y)
            losses.append(loss)
            norm = np.sqrt(sum((d*d).sum() for d in g.values()))
            lr = .002*min(1.,step/32)*(.1+.9*(1+math.cos(math.pi*step/nsteps))/2)
            for k in p:
                d = g[k]/max(1.,norm)
                m[k] = .9*m[k]+.1*d
                v[k] = .999*v[k]+.001*d*d
                update = m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1e-8)
                p[k] -= lr*(update + .01*p[k])
        scores = evaluate(p,validation)
        log.append(dict(train_loss=float(np.mean(losses)),**scores))
        print(config,seed,epoch,log[-1],round(process_time()-before,2),flush=True)
        if scores['nll'] < best:
            best, selected = scores['nll'],epoch
            net.save(p,directory/f'{config}-{seed}.json')
    return dict(config=config,seed=seed,shape=CONFIGS[config],parameters=sum(a.size for a in p.values()),
                train_worlds=384,train_groups=len(data),epochs=log,selected=selected,
                cpu_s=process_time()-before,wall_s=perf_counter()-clock,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('config',choices=CONFIGS)
    parser.add_argument('seed',type=int,choices=STARTS)
    args = parser.parse_args()
    stats = fit(args.directory,args.config,args.seed)
    (args.directory/f'{args.config}-{args.seed}.log.json').write_text(json.dumps(stats,indent=2)+'\n')
