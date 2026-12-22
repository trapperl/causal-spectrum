"""Train pass predictors and construct the three disjoint test inputs."""
import argparse
from pathlib import Path

import numpy as np

from .active_experiment import digest
from .memory_policy import fit, quality_index
from .memory_world import NOISE, materialize, read, save, training

VARIANTS = ('full','no_harmonic','snapshot')
BUDGET = 45


def gauges():
    # Each observation is the RMS of a separate 16x16 blank calibration patch.
    rng = np.random.default_rng(90666)
    def blank(scale):
        return float(np.sqrt(np.square(rng.normal(0.,scale,256)).mean()))
    centers = [float(np.mean([blank(s) for _ in range(64)])) for s in NOISE]
    offers = [dict(sensor=tag,reading=blank(s)) for tag in ('a','b') for s in NOISE]
    return centers, offers


def train(out):
    import sklearn
    rows = read(out,'fit')
    hist, targets = [], []
    for history,q,y in training(rows):
        if q==0:
            hist.append(history)
            targets.append([])
        targets[-1].append(y)
    centers, _ = gauges()
    for name in VARIANTS:
        model = fit(hist,targets,name,centers)
        model.save(out/f'memory-{name}.json')
    meta = dict(sklearn=sklearn.__version__,seed=90665,fit_digest=digest(rows),
                streams=sum(len(r['cache']) for r in rows),
                prefixes=len(hist),centers=centers,passes=np.sum(targets,axis=0).tolist())
    save(out/'training.json',meta)
    print('Calibration',meta,flush=True)


def prepare(out):
    items, bank, key = materialize(read(out,'test'))
    centers, offers = gauges()
    order = np.random.default_rng(90667).permutation(6).tolist()
    save(out/'queue.json',items)
    save(out/'observations.json',bank)
    save(out/'answer-key.json',key)
    save(out/'offers.json',dict(offers=offers,example=order))
    print('Pending',len(items),'example order',order,'gauge bins',
          [quality_index(o['reading'],centers) for o in offers],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/memory'))
    parser.add_argument('--phase',choices=['train','prepare','both'],default='both')
    args=parser.parse_args()
    if args.phase!='prepare':
        train(args.out)
    if args.phase!='train':
        prepare(args.out)


if __name__=='__main__':
    main()
