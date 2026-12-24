"""101. Cross the source of eight transitions with the first question in the graph."""
from itertools import product

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch as branch
import scope_core
import shared_run

SOURCES = ('stream','fresh','paired')
METHODS = ('greedy','command')
STEPS = 128


def check(ok):
    if not ok:
        raise ValueError('Invalid coverage study')


def training(seed,stride,source):
    check(source in SOURCES)
    scenes = grid._scenes(seed,101001,8)
    first = np.random.default_rng([seed,101002]).integers(2,size=4,dtype='u1')
    cmds = np.column_stack([first,1-first]).ravel()
    xs,ys = [],[]
    state = scenes[:1]
    for t,c in enumerate(cmds):
        if source!='stream':
            j = t if source=='fresh' else t//2
            state = scenes[j:j+1]
        xs.append(state)
        state = grid._reference(state,c.reshape(1),stride)
        ys.append(state)
    return grid._window(np.concatenate(xs),cmds),np.concatenate(ys).ravel()


def local_errors(graph,stride):
    """Test each physical input tuple. Resolve any extra questions in all possible ways."""
    ids = grid._oracle(stride)
    entries = [list(p) for p in product(*(range(2 if j==grid.CMD else 3) for j in ids))]
    values = np.asarray(entries,dtype='u1')
    center,cmd,neg1,neg2,pos1,pos2 = values.T
    behind = np.where(cmd,(neg1==0)&(neg2==1),(pos1==0)&(pos2==1))
    clear = np.where(cmd,(pos1==0)&(pos2==0),(neg1==0)&(neg2==0))
    expect = np.where((center==1)&clear,0,np.where((center==0)&behind,1,center))
    root,nodes = graph
    known = dict(zip(ids,values.T,strict=True))
    wrong = np.zeros(len(values),bool)

    def visit(ref,mask):
        if ref<3:
            wrong[mask] |= expect[mask]!=ref
            return
        col,*edges = nodes[ref-3]
        if col in known:
            for j,child in enumerate(edges):
                chosen = mask & (known[col]==j)
                if chosen.any():
                    visit(child,chosen)
        else:
            # A repeated query must give the same byte earlier in the path.
            for j,child in enumerate(edges):
                known[col] = j
                visit(child,mask)
            del known[col]
    visit(root,np.ones(len(values),bool))
    return int(wrong.sum())


def _trial(seed):
    stride = branch.stride_for(seed)
    models,hashes = {},{}
    for source in SOURCES:
        x,y = training(seed,stride,source)
        hashes[source] = grid._hash(x,y)
        for mode in METHODS:
            models[source+'_'+mode] = scope_core.fit(x,y,seed,mode=='command')
    test = np.repeat(grid._scenes(seed,101003,1),2,axis=0)
    a = np.random.default_rng([seed,101004]).integers(2,size=STEPS,dtype='u1')
    cmds = np.column_stack([a,1-a])
    paths = {k:branch.forecast(g,test,cmds,branch.step) for k,g in models.items()}
    # Freeze both paths for all six learners before scoring any test transition.
    real = branch.forecast(stride,test,cmds,lambda v,x,c:grid._reference(x,c,v))
    active = real[-2]!=real[-1]
    records = {}
    for k,p in paths.items():
        root,nodes = models[k]
        hit = (real[-2]==p[-2]) & (real[-1]==p[-1]) & active
        union = active | (p[-2]!=p[-1])
        records[k] = dict(root=root,nodes=nodes.tolist(),local=local_errors(models[k],stride),
                          errors=(p!=real).sum((0,2,3)).tolist(),hit=int(hit.sum()),union=int(union.sum()),
                          prediction=grid._hash(p))
    return dict(stride=list(stride),training=hashes,test=grid._hash(test,cmds),
                truth=grid._hash(real),active=int(active.sum()),models=records)


def _stats(worlds):
    totals,measures = {},{}
    for source,mode in product(SOURCES,METHODS):
        k = source+'_'+mode
        rows = [w['models'][k] for w in worlds]
        for w,r in zip(worlds,rows,strict=True):
            check(0<=r['hit']<=w['active']<=r['union']<=8192 and r['union']>0
                  and len(r['errors'])==2 and 0<=min(r['errors'])<=max(r['errors'])<=4096*STEPS
                  and 0<=r['local']<=486 and (r['local'] or sum(r['errors'])==0))
        exact = (np.array([r['errors'] for r in rows])==0).mean(1)
        local = np.array([r['local']==0 for r in rows],float)
        terminal = np.array([r['hit']/r['union'] for r in rows])
        measures[k] = dict(paths=exact,local=local,terminal=terminal)
        totals[k] = dict(exact_paths=int(exact.sum()*2),exact_laws=int(local.sum()),
                         terminal=float(terminal.mean()),median_bytes=float(np.median(
                             [2+8*len(r['nodes']) for r in rows])))

    def compare(a,b):
        return {k:next_hidden._paired(v-measures[b][k]) for k,v in measures[a].items()}

    paired = {s:compare(s+'_command',s+'_greedy') for s in SOURCES}
    resets = {m:{s:compare(s+'_'+m,'stream_'+m) for s in SOURCES[1:]} for m in METHODS}
    n = len(worlds)
    main = totals['stream_command']
    activity = float(np.mean([w['active'] for w in worlds])/8192)
    decision = dict(active=activity>=.05,local=main['exact_laws']>=.80*n,
                    transfer=main['exact_paths']>=.80*2*n and main['terminal']>=.98,
                    gain=all(paired['stream'][k]['supported'] for k in ('paths','local')))
    decision['passed'] = all(decision.values())
    return dict(scores=totals,activity=activity,command_gain=paired,reset_gain=resets,decision=decision)


def run(seed,pilot=False):
    worlds = [_trial(seed+i) for i in range(2 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,digest=shared_run.digest(worlds),**_stats(worlds))


def verify(r):
    worlds = r['worlds']
    check(len(worlds)==(2 if r['pilot'] else 24) and shared_run.digest(worlds)==r['digest'])
    for i,w in enumerate(worlds):
        check(w['stride']==list(branch.stride_for(r['seed']+i)))
        check(set(w['models'])=={a+'_'+b for a,b in product(SOURCES,METHODS)})
        for k,entry in w['models'].items():
            nodes = entry['nodes']
            check(0<=entry['root']<3+len(nodes))
            for j,(col,*edges) in enumerate(nodes):
                check(0<=col<=grid.CMD and len(edges)==3 and 0<=min(edges)<=max(edges)<j+3)
            if k.endswith('command'):
                check(nodes[entry['root']-3][0]==grid.CMD)
            graph = entry['root'],np.array(nodes,dtype='<u2')
            check(local_errors(graph,w['stride'])==entry['local'])
    for k,v in _stats(worlds).items():
        check(v==r[k])
