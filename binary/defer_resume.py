"""Resume an interleaved queue from compact records and new reports alone."""
import argparse
from pathlib import Path

import numpy as np

from defer_policy import context,resume
from logic_rules import load


def read(path,keys):
    with np.load(path,allow_pickle=False) as saved:
        if set(saved.files)!=set(keys):
            raise ValueError('Unexpected fields in checkpoint or reports')
        return {k:saved[k] for k in keys}


def restore(out,seed):
    policy = load(out/'policies.json')['policies']['main']
    ctx = context(seed,policy['unit'])
    queue = read(out/f'pending-{seed}.npz',('ids','pair','margin','seen'))
    returns = read(out/f'new-{seed}.npz',('ids','reports'))
    result = resume(ctx,queue,returns['ids'],returns['reports'],policy)
    np.savez_compressed(out/f'resumed-{seed}.npz',**result)
    keep = result['answer']<0
    left = {k:result[k][keep] for k in ('ids','margin','seen')}
    np.savez_compressed(out/f'open-{seed}.npz',pair=queue['pair'][keep],**left)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('seed',type=int)
    args=p.parse_args()
    restore(args.out,args.seed)
