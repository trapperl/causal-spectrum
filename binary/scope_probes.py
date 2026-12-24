"""110. Can six controlled interventions per action identify a new hidden field?"""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import scope_patches as patches
import shared_run

N = patches.N
METHODS = ('spaced','shuffled','ordinary','many','known')


def _check(ok):
    if not ok:
        raise ValueError('Invalid probe evidence')


def _sources():
    return {**patches._sources(),'patches':sha256(Path(patches.__file__).read_bytes()).hexdigest()}


def probes(seed,shuffle=False):
    # Every origin is occupied exactly once. Separate potential target rows,
    # then separate columns whose candidate destinations could overlap.
    y,x = np.indices((N,N))
    color = 3*(y%2)+x%3
    if shuffle:
        color = np.random.default_rng([seed,110001]).permutation(color.ravel()).reshape(N,N)
    return (color==np.arange(6)[:,None,None]).astype('u1')


def _observe(layout,arrays):
    return np.stack([patches._infer(x,patches._true(x,layout,b)[0])
                     for b,x in enumerate(arrays)])


def _learn(seed):
    # One source field for the entire study, never used for transfer scoring.
    layout = patches._field(seed)
    panels = probes(seed)
    links = _observe(layout,[panels,panels])
    trials = []
    for b in (0,1):
        scene = patches._scenes(seed,110002+b,patches.FIT)
        trials.append((scene,patches._true(scene,layout,b)[0]))
    return patches._fit(trials,links,seed)


def _trial(s,model):
    layout = patches._field(s)
    a,b = probes(s),probes(s,True)
    natural = [patches._scenes(s,110004+j,96) for j in range(2)]
    maps = [_observe(layout,[a,a]),_observe(layout,[b,b]),
            _observe(layout,[x[:6] for x in natural]),_observe(layout,natural)]
    test = patches._scenes(s,110006,1)[0]
    cmds = np.random.default_rng([s,110007]).integers(2,size=patches.STEPS,dtype='u1')
    pred = [patches._forecast(model,m,test,cmds) for m in maps]
    known = np.stack([2-layout,layout])
    pred.append(patches._forecast(model,known,test,cmds))
    # Every method has the same trained graph. Only the link table changes.
    return dict(input_sha256=grid._hash(layout,a,b,test,cmds),map_sha256=grid._hash(*maps),
                mistakes=[int((m!=known).sum()) for m in maps],
                **patches._score(layout,test,cmds,pred))


def _stats(worlds):
    n = len(worlds)
    counts = np.array([w['counts'] for w in worlds])
    errors = np.array([w['errors'] for w in worlds])
    misses = np.array([w['mistakes'] for w in worlds])
    _check(counts.shape==(n,5,5,2) and errors.shape==(n,5,2) and misses.shape==(n,4)
           and 0<=misses.min()<=misses.max()<=2*N*N
           and 0<=errors.min()<=errors.max()<=N*N*patches.STEPS)
    good,total = counts[:,:,:,0],counts[:,:,:,1]
    _check(good.min()>=0 and (good<=total).all() and total.min()>0
           and total.max()<=2*N*N*patches.STEPS and (total[:,:,2:4]==total[:,:1,2:4]).all())
    rates = good/total
    scores,paired = {},{}
    for j,name in enumerate(METHODS):
        score = dict(zip(patches.METRICS,rates[:,j].mean(0).tolist(),strict=True))
        if j<4:
            score.update(incorrect_links=int(misses[:,j].sum()),
                         link_accuracy=float(1-misses[:,j].mean()/(2*N*N)))
        score['exact_paths'] = int((errors[:,j]==0).sum())
        scores[name] = score
        if j:
            paired[name] = {k:next_hidden._paired(rates[:,0,i]-rates[:,j,i])
                            for i,k in enumerate(patches.METRICS)}
    main = scores['spaced']
    many = paired['many']['boundary']
    crossing,collision = total[:,0,2:4].sum(0).tolist()
    decision = dict(exposure=min(crossing,collision)>=50*n,
                    discovery=main['incorrect_links']==0,
                    paths=main['exact_paths']>=.95*2*n,
                    motion=min(main[k] for k in patches.METRICS)>=.98,
                    advantage=all(paired[k][metric]['supported'] for k in ('shuffled','ordinary')
                                  for metric in ('boundary','crossing','collision')),
                    retention=many['gain']-2*many['se']>-.01)
    decision['passed'] = all(decision.values())
    return dict(scores=scores,paired=paired,links=2*n*N*N,crossings=crossing,collisions=collision,
                decision=decision)


def run(seed,pilot=False):
    model = _learn(seed)
    # Freeze one model for every held-out layout. There is no target graph fit.
    model[1].setflags(write=False)
    worlds = [_trial(seed+1+i,model) for i in range(2 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,sources=_sources(),
                graph=dict(root=model[0],nodes=model[1].tolist(),nbytes=2+model[1].nbytes),
                digest=shared_run.digest(worlds),**_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(r['sources']==_sources() and len(worlds)==(2 if r['pilot'] else 24)
           and shared_run.digest(worlds)==r['digest'])
    g = r['graph']
    _check(0<=g['root']<3+len(g['nodes']) and g['nbytes']==2+8*len(g['nodes']))
    for i,(a,*refs) in enumerate(g['nodes']):
        _check(a in (grid.CMD,grid.MIDDLE,0,1,2) and len(refs)==3 and 0<=min(refs)<=max(refs)<3+i)
    for i,w in enumerate(worlds):
        s = r['seed']+1+i
        scene = patches._scenes(s,110006,1)[0]
        cmds = np.random.default_rng([s,110007]).integers(2,size=patches.STEPS,dtype='u1')
        _check(w['input_sha256']==grid._hash(patches._field(s),probes(s),probes(s,True),scene,cmds))
    for k,v in _stats(worlds).items():
        _check(v==r[k])
