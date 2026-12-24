"""102. Hold the evidence fixed, condition on the present cell and/or the action."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch as branch
import reach_control as stream
import scope_core
import scope_coverage
import shared_run


METHODS = ('free','command','state','both')
HORIZON = 128


def _check(ok):
    if not ok:
        raise ValueError('Invalid state study')


def fit(x,y,seed,mode='both'):
    """Split on known observables only. Remaining questions use the 099 learner."""
    _check(mode in METHODS)
    if mode in ('free','command'):
        return scope_core.fit(x,y,seed,mode=='command')
    # Keep 099's ternary decision graph format. Each state can choose unrelated inputs.
    nodes = []
    bits = range(2) if mode=='both' else [None]
    roots = []
    for bit in bits:
        part = x[:,grid.CMD]==bit if bit is not None else np.ones(len(y),bool)
        _check(part.any())
        children = []
        for value in range(3):
            mask = part & (x[:,grid.MIDDLE]==value)
            if not mask.any():
                children.append(int(np.bincount(y[part]).argmax()))
                continue
            root,sub = branch.learn(x[mask],y[mask],seed)
            delta = len(nodes)
            children.append(root+delta if root>=3 else root)
            for j,*edges in sub.tolist():
                nodes.append([j,*[v+delta if v>=3 else v for v in edges]])
        roots.append(3+len(nodes))
        nodes.append([grid.MIDDLE,*children])
    if mode=='both':
        nodes.append([grid.CMD,*roots,0])
    _check(len(nodes)+2<=65535)
    return len(nodes)+2,np.asarray(nodes,dtype='<u2')


def _trial(s):
    stride = branch.stride_for(s)
    x,y = stream._observe(s,stride)
    graphs = {k:fit(x,y,s,k) for k in METHODS}
    start = np.repeat(grid._scenes(s,102001,1),2,axis=0)
    bits = np.random.default_rng([s,102002]).integers(2,size=HORIZON,dtype='u1')
    cmds = np.column_stack([bits,1-bits])
    locked = {k:branch.forecast(rule,start,cmds,branch.step) for k,rule in graphs.items()}
    truth = branch.forecast(stride,start,cmds,lambda v,x,c:grid._reference(x,c,v))
    active = truth[-2]!=truth[-1]
    models = {}
    for k,path in locked.items():
        rule = graphs[k]
        hit = active & (path[-2]==truth[-2]) & (path[-1]==truth[-1])
        union = active | (path[-2]!=path[-1])
        models[k] = dict(root=rule[0],nodes=rule[1].tolist(),
                         local=scope_coverage.local_errors(rule,stride),
                         errors=(path!=truth).sum((0,2,3)).tolist(),
                         hit=int(hit.sum()),union=int(union.sum()),prediction=grid._hash(path))
    return dict(stride=list(stride),active=int(active.sum()),data=grid._hash(x,y,start,cmds),
                truth=grid._hash(truth),models=models)


def _stats(worlds):
    n = len(worlds)
    summary,values = {},{}
    for k in METHODS:
        rows = [w['models'][k] for w in worlds]
        for w,m in zip(worlds,rows,strict=True):
            _check(0<=m['hit']<=w['active']<=m['union']<=8192 and m['union']>0
                   and 0<=m['local']<=486 and len(m['errors'])==2
                   and 0<=min(m['errors'])<=max(m['errors'])<=HORIZON*4096
                   and (m['local'] or not sum(m['errors'])))
        exact = (np.array([r['errors'] for r in rows])==0).mean(1)
        local = np.array([r['local']==0 for r in rows],float)
        terminal = np.array([r['hit']/r['union'] for r in rows])
        values[k] = dict(exact=exact,local=local,terminal=terminal)
        summary[k] = dict(exact_paths=int(exact.sum()*2),exact_laws=int(local.sum()),
                          terminal=float(terminal.mean()),median_bytes=float(np.median(
                              [2+8*len(r['nodes']) for r in rows])))
    paired = {k:{m:next_hidden._paired(v-values[k][m]) for m,v in values['both'].items()}
              for k in METHODS[:-1]}
    activity = float(np.mean([w['active'] for w in worlds])/8192)
    main = summary['both']
    decision = dict(activity=activity>=.05,exact_laws=main['exact_laws']>=.80*n,
                    forecast=main['exact_paths']>=.80*2*n and main['terminal']>=.98,
                    gain=all(paired[k]['exact']['supported'] for k in ('free','command')))
    decision['passed'] = all(decision.values())
    return dict(scores=summary,paired=paired,activity=activity,decision=decision)


def _dep():
    return sha256(Path(scope_coverage.__file__).read_bytes()).hexdigest()


def run(seed,pilot=False):
    worlds = [_trial(seed+i) for i in range(3 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,coverage_source=_dep(),
                digest=shared_run.digest(worlds),**_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(len(worlds)==(3 if r['pilot'] else 24) and r['digest']==shared_run.digest(worlds)
           and r['coverage_source']==_dep())
    for i,w in enumerate(worlds):
        _check(w['stride']==list(branch.stride_for(r['seed']+i)) and set(w['models'])==set(METHODS))
        for k,m in w['models'].items():
            nodes = m['nodes']
            _check(0<=m['root']<3+len(nodes))
            for j,(address,*edges) in enumerate(nodes):
                _check(0<=address<=grid.CMD and len(edges)==3 and 0<=min(edges)<=max(edges)<j+3)
            if k=='both':
                top = nodes[m['root']-3]
                _check(top[0]==grid.CMD and all(nodes[j-3][0]==grid.MIDDLE for j in top[1:3]))
            _check(m['local']==scope_coverage.local_errors((m['root'],nodes),w['stride']))
    for k,v in _stats(worlds).items():
        _check(v==r[k])
