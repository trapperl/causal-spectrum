"""Fit a decision policy from outcome costs, with no labels for deferral or reopening."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from defer_policy import context,opening,path
from defer_world import stream
from logic_rules import save
from recovery_model import codes
from recovery_train import checkpoint
from sense_world import SEEDS

DEFAULT = Path('runs/defer')
# wrong decision, pending at the horizon, one tick of waiting
COSTS = {'main':(1000,50,1),'strict':(1000,10,0),'urgent':(1000,200,4)}


def trials(scores,changed,start,later):
    """Return signed terminal scores and tick, including -1 when no choice was made."""
    condition = changed & (np.abs(scores[:,1:])>=later)
    tick = np.where(np.abs(scores[:,0])>=start,0,
                    np.where(condition.any(1),1+condition.argmax(1),-1))
    return scores[np.arange(len(tick)),tick],tick


def train(out):
    out.mkdir(parents=True,exist_ok=True)
    pool = {}
    for seed in SEEDS:
        d = stream(seed,'train',4,51)
        truth = codes(checkpoint(seed),d['reference'])
        for unit in ('group','device'):
            ctx = context(seed,unit)
            state = opening(ctx,d['panel'],d['initial'])
            assert (state[0]==truth[:,None]).any(1).all()
            right = state[0][:,1]==truth
            for gate in range(4):
                scores,changed = path(ctx,state,d['mix'],gate)
                for start,later in product(range(1,5),range(1,7)):
                    final,tick = trials(scores,changed,start,later)
                    row = np.array([((tick>=0)&((final>0)!=right)).sum(),
                                    (tick<0).sum(),np.where(tick<0,changed.shape[1],tick).sum()])
                    k = (unit,gate,start,later)
                    pool[k] = pool.get(k,0)+row
    def select(cost,allowed=None):
        # Resolve identical costs by fewer mistakes, then fewer pending cases,
        # then the policy key. Ties cannot depend on test performance.
        choices = [(int(row@cost),tuple(row.tolist()),key) for key,row in pool.items()
                   if allowed is None or key[0]==allowed]
        value,counts,(unit,gate,start,later) = min(choices)
        return dict(unit=unit,gate=gate,start=start,later=later,loss=value,counts=counts)
    policies = {k:select(c) for k,c in COSTS.items()}
    policies['device'] = select(COSTS['main'],'device')
    save(out/'policies.json',dict(policies=policies,costs=COSTS,search=len(pool)))
    print(policies)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    train(p.parse_args().out)
