"""Post-run checks of the saved models in 099 and 100. No parameter updates."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import extend_inputs as grid
import reach_branch as branch
import reach_control as control
import reach_run


def graph(entry):
    return entry['root'],np.asarray(entry['nodes'],dtype='<u2').reshape(-1,4)


def complete(entry,stride):
    """Exhaust both commands and all states of the five relevant cells, if sufficient."""
    root,nodes = graph(entry)
    ids = grid._oracle(stride)
    if not set(nodes[:,0]).issubset(ids):
        return None
    # Check with an independent scalar decoder and a center-cell transition.
    misses = 0
    for cmd in (0,1):
        for values in product(range(3),repeat=5):
            center,near_neg,far_neg,near_pos,far_pos = values
            query = dict(zip(ids,(center,cmd,*values[1:]),strict=True))
            ahead,behind = (near_pos,far_pos),(near_neg,far_neg)
            if not cmd:
                ahead,behind = behind,ahead
            expected = center
            if center==1 and ahead==(0,0):
                expected = 0
            elif center==0 and behind==(0,1):
                expected = 1
            out = root
            while out>=3:
                col,*children = nodes[out-3]
                out = children[query[col]]
            misses += int(out!=expected)
    return misses


def replay_control(w,s):
    start = grid._scenes(s,100003,1)
    goals = np.array(w['goals'])
    # Rebuild the model's full menu without sharing any simulated prefixes.
    end = np.repeat(start,control.PLANS,axis=0)
    real = end.copy()
    model = graph(w['paths']['eight'])
    for cmd in control._plans().T:
        end = branch.step(model,end,cmd)
        real = grid._reference(real,cmd,w['stride'])
    def rewards(boards):
        return np.column_stack([np.count_nonzero(
            boards[:,8*(a//8):8*(a//8+1),8*(a%8):8*(a%8+1)]==1,axis=(1,2)) for a in goals])
    if (grid._hash(end)!=w['end_sha256'] or control._pack(rewards(end))!=w['predicted']
            or control._pack(rewards(real))!=w['actual']
            or int((end==real).all((1,2)).sum())!=w['exact_endpoints']):
        raise ValueError('Plan evidence mismatch')
    rng = np.random.default_rng([s,100004])
    rng.choice(64,control.GOALS,replace=False)
    bits = rng.integers(2,size=control.STEPS,dtype='u1')
    cmds = np.column_stack([bits,1-bits])
    test = np.repeat(start,2,axis=0)
    truth = branch.forecast(w['stride'],test,cmds,lambda v,x,c:grid._reference(x,c,v))
    if grid._hash(truth,real)!=w['truth_sha256']:
        raise ValueError('Reference replay mismatch')
    for record in w['paths'].values():
        p = branch.forecast(graph(record),test,cmds,branch.step)
        if (grid._hash(p)!=record['path_sha256']
                or record['path_errors']!=(p!=truth).sum((0,2,3)).tolist()):
            raise ValueError('Rollout mismatch')


def audit(row):
    reach_run.check(row)
    r = row['result']
    if row['study']==99:
        methods = {k:[w[k]['grouped'] for w in r['worlds']] for k in ('pair','stream')}
    elif row['study']==100:
        methods = {k:[w['paths'][k] for w in r['worlds']] for k in control.METHODS}
        for i,w in enumerate(r['worlds']):
            replay_control(w,r['seed']+i)
    else:
        raise ValueError('Expected a saved decision graph study')
    return {k:[complete(e,w['stride']) for e,w in zip(records,r['worlds'],strict=True)]
            for k,records in methods.items()}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('record',type=Path)
    data = json.loads(parser.parse_args().record.read_text())
    for label,counts in audit(data).items():
        print(label,'exact local tables',counts.count(0),'of',len(counts),
              'errors out of 486 per table (None if extra inputs)',counts)
