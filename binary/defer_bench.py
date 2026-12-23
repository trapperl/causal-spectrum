"""Blind selective decisions, cold restart, independent returns and controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from defer_metrics import merge,score
from defer_policy import begin,context,resume,align
from defer_resume import read
from defer_train import DEFAULT
from defer_world import stream,STEPS
from logic_rules import load
from recovery_model import codes
from recovery_train import checkpoint
from sense_memory import readout,remember
from sense_world import SEEDS,channels,targets
from source_train import previous


def restore(out,seed,queue,ids,reports,expected):
    np.savez_compressed(out/f'pending-{seed}.npz',**queue)
    np.savez_compressed(out/f'new-{seed}.npz',ids=ids,reports=reports)
    subprocess.run([sys.executable,str(Path(__file__).with_name('defer_resume.py')),
                    str(out),str(seed)],check=True)
    got = read(out/f'resumed-{seed}.npz',expected.keys())
    for k in got:
        np.testing.assert_array_equal(got[k],expected[k])
    return got


def predict(ctx,policy,identifiers,panel,initial,reports,permutation,variant='',restart=None):
    first,immediate,queue = begin(ctx,panel,initial,identifiers,policy)
    waiting = np.flatnonzero(immediate<0)
    order = permutation[immediate[permutation]<0]
    ids = identifiers[order]
    packets = reports[order]
    if variant=='forget':
        queue['margin'].fill(0)
    online = resume(ctx,queue,ids,packets,policy)
    if restart is not None:
        online = restore(*restart,queue,ids,packets,online)
    answer = immediate.copy()
    when = np.where(immediate<0,-1,0).astype(np.int16)
    visits = np.zeros((len(panel),reports.shape[1]),bool)
    pos = align(identifiers[waiting],online['ids'])
    answer[waiting] = online['answer'][pos]
    when[waiting] = online['when'][pos]
    visits[waiting] = online['visits'][pos]
    if variant=='frozen':
        answer,when = immediate,np.where(immediate<0,-1,0)
        visits[:] = False
    elif variant=='deadline':
        left = online['answer']<0
        rows = waiting[left]
        m = online['margin'][left]
        answer[rows] = np.where(m==0,first[rows],queue['pair'][left,(m>0).astype(int)])
        when[rows] = reports.shape[1]
    elif variant=='first':
        answer,when = first,np.zeros_like(first)
        visits[:] = False
    return dict(first=first,answer=answer,when=when,visits=visits)


def rollout(model,seed,truth,answer):
    """Use only committed states in the original model for 16 more taps."""
    kept = answer>=0
    if not kept.any():
        return 0
    m = np.asarray(previous(seed)['memory'],np.uint8)[answer[kept]]
    f = truth[kept].copy()
    taps = channels(seed)['touch']
    events = np.zeros((len(f),16,model['channels']),np.uint8)
    rng = np.random.default_rng([88203,seed])
    events[:,:,taps] = rng.integers(1,3,size=(len(f),16,3),dtype=np.uint8)
    f[:,2] ^= ((events[:,:,taps[0]]==2).sum(1)%2).astype(np.uint8)
    return int((readout(model,remember(model,events,m))==targets(f)).all(1).sum())


def run_seed(job):
    seed,out = job
    policies = load(out/'policies.json')['policies']
    main = policies['main']
    model = checkpoint(seed)
    d = stream(seed)
    rng = np.random.default_rng([88202,seed])
    n = len(d['reference'])
    ids = rng.permutation(n).astype(np.int64) + seed*100000
    perm = rng.permutation(n)
    archive,results = {},{}
    def trial(label,policy,variant='',branch='mix',wiring='shared'):
        ctx = context(seed,policy['unit'],wiring)
        r = predict(ctx,policy,ids,d['panel'],d['initial'],d[branch],perm,variant,
                    (out,seed) if label=='main' else None)
        for k,v in r.items():
            archive[label+'_'+k]=v
        truth = codes(model,d['reference'])
        returning = d['returning'] if branch=='mix' else np.full(n,branch=='follow')
        if wiring=='global':
            returning = np.zeros(n,bool)
        result = score(truth,r['first'],r['answer'],r['when'],returning)
        for name,mask in [('total',np.ones(n,bool)),('echo',~returning),('returning',returning)]:
            result[name]['visits']=int(r['visits'][mask].sum())
            result[name]['reopened']=int(r['visits'][mask].any(1).sum())
        results[label] = result
        return r

    active = trial('main',main)
    trial('immediate',main,'first')
    trial('no_return_policy',main,'frozen')
    trial('force_at_end',main,'deadline')
    trial('forget_support',main,'forget')
    trial('allow_repeats',dict(main,gate=3))
    for name in ('strict','urgent','device'):
        trial(name,policies[name])
    trial('all_return',main,branch='follow')
    trial('echo_only',main,branch='echo')
    truth = codes(model,d['reference'])
    predicted = rollout(model,seed,d['factors'],active['answer'])
    queue = read(out/f'open-{seed}.npz',('ids','pair','margin','seen'))
    pending = np.flatnonzero(active['answer']<0)
    # An additional independent-return stream for the echo-only pending cases.
    # Preserve the original state and schedule. This tests delay invariance.
    rows = pending[~d['returning'][pending]]
    pos = align(ids[pending],queue['ids'])
    subset = pos[~d['returning'][pending]]
    late = resume(context(seed,main['unit']),{k:v[subset] for k,v in queue.items()},
                  ids[rows],d['follow'][rows],main)
    for field in ('when','answer','visits'):
        np.testing.assert_array_equal(late[field],archive['all_return_'+field][rows])
    archive.update(episode=ids,truth=truth,returning=d['returning'],
                   late_rows=rows,late_answer=late['answer'],late_when=late['when'])
    audit = dict(reloaded=results['main']['total']['deferred'],after16=predicted,
                 late_n=len(rows),late_resolved=int((late['when']>=0).sum()),
                 late_correct=int((late['answer']==truth[rows]).sum()))
    d = stream(seed,mode='global')
    trial('global',main,wiring='global')
    d = stream(seed,mode='rewired')
    trial('stale',main)
    trial('refit',main,wiring='rewired')
    np.savez_compressed(out/f'traces-{seed}.npz',**archive)
    print(seed,audit,flush=True)
    return results,audit


def bench(out,workers):
    total,worlds,audit = {},{},{}
    with ProcessPoolExecutor(workers) as pool:
        for seed,(result,checks) in zip(SEEDS,pool.map(run_seed,[(s,out) for s in SEEDS])):
            for name,v in result.items():
                merge(total.setdefault(name,{}),v)
            worlds[seed] = result['main']['total']
            for k,v in checks.items():
                audit[k] = audit.get(k,0)+v
    for name,row in total.items():
        t=row['total']
        print(name,*[t[k] for k in ('initial_answered','deferred','delayed_answered',
              'delayed_correct','pending','correct','wrong','caught','overturned')])
    print('restart',audit)
    (out/'deferral.json').write_text(json.dumps(dict(totals=total,worlds=worlds,
           audit=audit),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    bench(args.out,args.workers)
