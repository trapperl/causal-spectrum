"""105. Does conditioning on both action and present state improve dense-board planning?"""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import reach_branch as graph
import reach_control as control
import reach_prune as jump
import scope_plans as plans
import scope_range as lengths
import scope_state as state
import shared_run


LENGTHS = (2,3)
METHODS = ('both','free')


def _check(ok):
    if not ok:
        raise ValueError('Invalid transfer experiment')


def _sources():
    return {Path(m.__file__).name:sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (plans,lengths,state,state.scope_coverage)}


def _draw(s):
    rng = np.random.default_rng([s,105001])
    stride = lengths.STRIDES[int(rng.integers(len(lengths.STRIDES)))]
    start = grid._scenes(s,105002,1)
    bits = rng.integers(2,size=4,dtype='u1')
    commands = np.column_stack([bits,1-bits]).ravel()
    (_,test),slots = plans._transfer(s)
    return stride,start,commands,test,slots


def _lock(rule,test,slots):
    # Use the entire 104 menu, with the 103 compiler as a speed optimization.
    model,predict = lengths._compile(rule)
    cur = test
    greedy = np.zeros(plans.G,dtype=int)
    for _ in range(control.DEPTH):
        cur = np.repeat(cur,2,axis=0)
        action = np.arange(len(cur),dtype='u1')%2
        for _ in range(control.HOLD):
            cur = predict(model,cur,action)
        scores = plans._score(cur,slots)
        left = 2*greedy
        idx = np.arange(plans.G)
        greedy = left+(scores[left+1,idx]>scores[left,idx])
    choice = scores.argmax(0)
    for a in cur,scores,choice,greedy:
        a.setflags(write=False)
    return cur,scores,choice,greedy


def _case(s):
    stride,start,commands,test,slots = _draw(s)
    pending = []
    for k in LENGTHS:
        x,y = lengths._stream(start,commands,(*stride,k))
        models = [state.fit(x,y,s,mode) for mode in METHODS]
        locked = [_lock(rule,test,slots) for rule in models]
        pending.append((models,locked,grid._hash(x,y)))
    # Both learners on both lengths choose before the first reference rollout.
    records = []
    for k,(models,locked,digest) in zip(LENGTHS,pending,strict=True):
        true = np.repeat(test,plans.P,axis=0)
        for cmd in control._plans().T:
            true = jump._target(true,cmd,(*stride,k))
        scores = plans._score(true,slots)
        guess = [e[0] for e in locked]
        records.append(dict(training=digest,graphs=[dict(root=r,nodes=n.tolist()) for r,n in models],
                            scores=plans._pack(scores,[e[1] for e in locked]),
                            exact=[int((b==true).all((1,2)).sum()) for b in guess],
                            choices=[e[2].tolist() for e in locked]+[locked[0][3].tolist()],
                            end_sha256=grid._hash(true,*guess)))
    return dict(stride=list(stride),data=grid._hash(start,commands,test,slots),cases=records)


def _stats(worlds):
    reports,checks = {},{}
    for j,k in enumerate(LENGTHS):
        cases = [w['cases'][j] for w in worlds]
        # In the 104 scorer the first entry is the candidate. Here it is 'both'.
        a = plans._summary(cases)
        for key in ('means','regret','optimal','unique_optimal','exact'):
            a[key]['both'] = a[key].pop('first')
        a['median_bytes'] = {name:float(np.median([2+8*len(r['graphs'][m]['nodes'])
                                                 for r in cases])) for m,name in enumerate(METHODS)}
        reports[str(k)] = a
        checks['planning_'+str(k)] = (a['informative']>=.90*a['goals'] and
                                     a['optimal']['both']>=.90*a['informative'] and
                                     a['regret']['both']<=.25 and
                                     all(a['paired'][c]['supported'] for c in plans.CONTROLS))
        checks['prediction_'+str(k)] = (a['exact']['both']>=.90*a['endpoints'] and
                                        a['exact_gain']['supported'])
        p = a['paired']['free']
        checks['reward_'+str(k)] = p['gain']-2*p['se']>-.25
    checks['passed'] = all(checks.values())
    return dict(reports=reports,decision=checks)


def run(seed,pilot=False):
    worlds = [_case(seed+i) for i in range(2 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,dependencies=_sources(),worlds=worlds,
                digest=shared_run.digest(worlds),**_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(len(worlds)==(2 if r['pilot'] else 24) and r['dependencies']==_sources()
           and r['digest']==shared_run.digest(worlds))
    for i,w in enumerate(worlds):
        stride,*data = _draw(r['seed']+i)
        _check(w['stride']==list(stride) and w['data']==grid._hash(*data) and len(w['cases'])==2)
        for case in w['cases']:
            _check(len(case['graphs'])==2)
            for entry in case['graphs']:
                nodes = entry['nodes']
                _check(0<=entry['root']<3+len(nodes))
                for j,(a,*refs) in enumerate(nodes):
                    _check(0<=a<=grid.CMD and len(refs)==3 and 0<=min(refs)<=max(refs)<j+3)
            candidate = case['graphs'][0]
            nodes = candidate['nodes']
            top = nodes[candidate['root']-3]
            _check(top[0]==grid.CMD and all(nodes[c-3][0]==grid.MIDDLE for c in top[1:3]))
    for k,v in _stats(worlds).items():
        _check(r[k]==v)
