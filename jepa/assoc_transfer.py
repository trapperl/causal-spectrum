"""Fresh location-change confirmation split for the exploratory shift correction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .assoc_world import arrays, paired_gallery, relocate, sample
from .model import JEPA
from .train import SEEDS


def confirm(job):
    root,out,seed=job
    rng=np.random.default_rng([93530,seed])
    teacher=JEPA.load(root/f'{seed}-baseline'/'step-320.npz')
    gallery,targets,_=paired_gallery(teacher,'mixed',rng)
    queries=[]
    for token,plane,position,k in targets:
        shifts=int(rng.integers(1,4))
        for _ in range(shifts):
            plane=relocate(plane,position)
            position=(position+1)%4
        for tag,n in [('moved',k),('conflict',4 if k!=4 else 6)]:
            queries.append((sample(teacher,plane,n,.10,rng),tag,token,n))
    rng.shuffle(gallery)
    rng.shuffle(queries)
    np.savez(out/f'{seed}-store.npz',tokens=[t for t,_ in gallery],
             **arrays([b for _,b in gallery]))
    np.savez(out/f'{seed}-queries.npz',**arrays([v[0] for v in queries],True))
    np.savez(out/f'{seed}-truth.npz',kind=[v[1] for v in queries],
             target=[v[2] for v in queries],count=[v[3] for v in queries])
    print('Held-out transfer',seed,len(queries),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--switches',type=Path,default=Path('runs/switches'))
    p.add_argument('--out',type=Path,default=Path('runs/association'))
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    folder=args.out/'transfer'
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(confirm,[(args.switches,folder,s) for s in SEEDS]))
