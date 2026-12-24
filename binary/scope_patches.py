"""108. Fixed hidden 2D regions, discovered links and learned collision outcomes."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch
import scope_coverage
import scope_state
import shared_run


N, STEPS = 48, 32
SHORT, LONG, FIT = 8, 96, 8
METHODS = ('long','short','global','shifted','known')
METRICS = ('interior','boundary','crossing','collision','terminal')
# Three possible destinations. Their actual address is hidden at every site.
D = (-1,0,1)
CELLS = N*N


def _check(ok):
    if not ok:
        raise ValueError('Invalid patch record')


def _sources():
    return {m.__name__:sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (scope_state,scope_coverage)}


def _field(s):
    rng = np.random.default_rng([s,108001])
    seeds = np.indices((6,6)).reshape(2,-1).T*8+rng.integers(8,size=(36,2))
    y,x = np.indices((N,N))
    def sq(a):
        return ((a+N//2)%N-N//2)**2
    dist = sq(y[:,:,None]-seeds[:,0])+sq(x[:,:,None]-seeds[:,1])
    return rng.permutation(np.tile(np.arange(3,dtype='u1'),12))[dist.argmin(2)]


def _scenes(s,tag,count):
    raw = np.random.default_rng([s,tag]).integers(100,size=(count,N,N))
    return ((raw<34).astype('u1')+2*(raw>=96).astype('u1'))


def _true(x,laws,bit):
    """Scorer. Source law chooses direction. Two or more incoming grains cancel."""
    routes = laws if bit else 2-laws
    moved = np.zeros_like(x,bool)
    incoming = np.zeros_like(x)
    wants = []
    for code,d in enumerate(D):
        src = (x==1)&(routes==code)&np.roll(x==0,(-1,-d),axis=(-2,-1))
        wants.append(src)
        incoming += np.roll(src,(1,d),axis=(-2,-1))
    for src,d in zip(wants,D):
        moved |= src&np.roll(incoming==1,(-1,-d),axis=(-2,-1))
    after = x-moved+(incoming==1)
    _check(np.array_equal((after==1).sum((-1,-2)),(x==1).sum((-1,-2))))
    return after,incoming,wants


def _infer(x,y):
    """Observed departures should coincide with arrivals at the linked site."""
    leave = (x==1)&(y==0)
    enter = (x==0)&(y==1)
    score = np.stack([(leave&np.roll(enter,(-1,-d),axis=(1,2))).sum(0) for d in D])
    return score.argmax(0).astype('u1')


def _indices(links):
    y,x = np.indices((N,N))
    return (((y+1)%N)*N+(x+links.astype(int)-1)%N).ravel()


def _features(x,idx,bit):
    """The router counts potential senders. The graph decides what moves."""
    frames = x.reshape(-1,CELLS)
    batch = len(frames)
    keys = idx[None]+CELLS*np.arange(batch)[:,None]
    counts = np.bincount(keys[frames==1],minlength=batch*CELLS).reshape(batch,CELLS)
    counts = np.minimum(counts,2).astype('u1')
    return {grid.MIDDLE:frames.ravel(),grid.CMD:np.full(x.size,bit,'u1'),
            0:counts.ravel(),1:frames[:,idx].ravel(),2:counts[:,idx].ravel()}


def _fit(examples,links,s):
    x = np.zeros((2*FIT*CELLS,grid.CMD+1),'u1')
    y = []
    for b,(start,end) in enumerate(examples):
        for col,v in _features(start,_indices(links[b]),b).items():
            x[b*start.size:(b+1)*start.size,col] = v
        y.append(end.ravel())
    return scope_state.fit(x,np.concatenate(y),s,'both')


def _forecast(rule,links,start,cmds):
    """Complementary paths share a start. Only prior predictions feed the next step."""
    idx = [_indices(m) for m in links]
    path = np.empty((len(cmds)+1,2,N,N),'u1')
    path[0] = start
    for t,bit in enumerate(cmds):
        for j,b in enumerate((int(bit),1-int(bit))):
            inputs = _features(path[t,j],idx[b],b)
            path[t+1,j] = np.broadcast_to(reach_branch.apply(rule,inputs.__getitem__),
                                         (CELLS,)).reshape(N,N)
    path.setflags(write=False)
    return path


def _score(laws,start,cmds,paths):
    # Boundary cells have at least one neighbor of differing material.
    edge = np.logical_or.reduce([laws!=np.roll(laws,(dy,dx),axis=(0,1))
                               for dy in D for dx in D])
    frame = np.stack([start,start])
    raw = np.zeros((len(METHODS),5,2),dtype=np.int64)
    actual = [frame]
    activity = 0
    pred = np.stack(paths)
    for t,bit in enumerate(cmds):
        outcomes = [_true(frame[j],laws,b) for j,b in enumerate((bit,1-bit))]
        after,inc = (np.stack([o[k] for o in outcomes]) for k in (0,1))
        active = frame!=after
        activity += int(active.sum())
        exact = (pred[:,t]==frame)&(pred[:,t+1]==after)
        hit = active&exact
        union = active|(pred[:,t]!=pred[:,t+1])
        crossing = np.zeros_like(active)
        complete = exact.copy()
        for i,d in enumerate(D):
            proposal = np.stack([o[2][i] for o in outcomes])
            arrival = np.roll(proposal,(1,d),axis=(-2,-1))
            # At a collision, require every contender AND the destination right.
            complete &= ~arrival|np.roll(exact,(1,d),axis=(-2,-1))
            crossing |= arrival&(inc==1)&(laws!=np.roll(laws,(1,d),axis=(0,1)))
        for j,(a,b) in enumerate(((hit&~edge,union&~edge),(hit&edge,union&edge),
                                   (complete&crossing,crossing),(complete&(inc>=2),inc>=2))):
            raw[:,j,0] += a.sum((-3,-2,-1))
            raw[:,j,1] += b.sum((-3,-2,-1))
        raw[:,4,0] = hit.sum((-3,-2,-1))
        raw[:,4,1] = union.sum((-3,-2,-1))
        frame = after
        actual.append(after)
    actual = np.stack(actual)
    errors = (pred!=actual).sum((1,3,4))
    return dict(counts=raw.tolist(),activity=activity,errors=errors.tolist(),
                truth=grid._hash(actual),forecast=grid._hash(pred))


def _trial(s):
    laws = _field(s)
    calibration = [_scenes(s,108002+b,LONG) for b in range(2)]
    targets = [_true(x,laws,b)[0] for b,x in enumerate(calibration)]
    examples = []
    for bit in range(2):
        x = _scenes(s,108004+bit,FIT)
        examples.append((x,_true(x,laws,bit)[0]))
    inferred = {name:np.stack([_infer(x[:k],y[:k]) for x,y in zip(calibration,targets)])
                for name,k in [('long',LONG),('short',SHORT)]}
    rules = {k:_fit(examples,links,s) for k,links in inferred.items()}
    links = inferred['long']
    inferred['global'] = np.stack([np.full_like(m,np.bincount(m.ravel()).argmax()) for m in links])
    inferred['shifted'] = np.roll(links,(N//2,N//2),axis=(1,2))
    start = _scenes(s,108006,1)[0]
    cmds = np.random.default_rng([s,108007]).integers(2,size=STEPS,dtype='u1')
    paths = [_forecast(rules['short' if k=='short' else 'long'],inferred[k],start,cmds)
             for k in METHODS[:-1]]
    # Keep diagnostic links separate. Use exactly the learned long graph.
    known = np.stack([2-laws,laws])
    paths.append(_forecast(rules['long'],known,start,cmds))
    return dict(links=[int((m==known).sum()) for m in inferred.values()],
                routes=grid._hash(*inferred.values()),inputs=grid._hash(laws,start,cmds),
                graphs={k:dict(root=int(root),nodes=nodes.tolist()) for k,(root,nodes) in rules.items()},
                **_score(laws,start,cmds,paths))


def _stats(worlds):
    a = np.array([w['counts'] for w in worlds])
    errors = np.array([w['errors'] for w in worlds])
    links = np.array([w['links'] for w in worlds])
    n = len(worlds)
    _check(a.shape==(n,5,5,2) and errors.shape==(n,5,2) and links.shape==(n,4)
           and 0<=links.min()<=links.max()<=2*CELLS and 0<=errors.min()<=errors.max()<=STEPS*CELLS)
    hits,denom = a[:,:,:,0],a[:,:,:,1]
    _check(a.dtype.kind=='i' and 0<=hits.min() and (hits<=denom).all() and denom.min()>0
           and denom.max()<=2*STEPS*CELLS and denom[:,:,4].max()<=2*CELLS
           and (denom[:,:,2:4]==denom[:,:1,2:4]).all())
    ratios = hits/denom
    metrics = {}
    for j,k in enumerate(METHODS):
        metrics[k] = dict(exact_paths=int((errors[:,j]==0).sum()),
                          **dict(zip(METRICS,ratios[:,j].mean(0).tolist())))
        if j<4:
            metrics[k]['link_accuracy'] = float(links[:,j].mean()/(2*CELLS))
    paired = {k:{m:next_hidden._paired(ratios[:,0,i]-ratios[:,j,i])
                 for i,m in enumerate(METRICS)} for j,k in enumerate(METHODS) if j}
    activity = np.array([w['activity'] for w in worlds])
    _check((activity>0).all() and (activity[:,None]<=denom[:,:,:2].sum(2)).all())
    exposure = float(activity.mean()/(2*STEPS*CELLS))
    crossings,collisions = denom[:,0,2:4].sum(0).tolist()
    decision = dict(exposure=exposure>=.05 and min(crossings,collisions)>=50*n,
                    trajectory=metrics['long']['exact_paths']>=.80*2*n,
                    short_gain=paired['short']['boundary']['supported'])
    for m in METRICS:
        decision[m] = (metrics['long'][m]>=(.95 if m=='terminal' else .90)
                       and all(paired[k][m]['supported'] for k in ('global','shifted')))
    decision['passed'] = all(decision.values())
    return dict(metrics=metrics,paired=paired,decision=decision,activity=exposure,
                crossings=crossings,collisions=collisions)


def run(seed,pilot=False):
    worlds = [_trial(seed+i) for i in range(2 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,source=_sources(),
                digest=shared_run.digest(worlds),**_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(r['seed']==(15400108 if r['pilot'] else 20800000)
           and len(worlds)==(2 if r['pilot'] else 24)
           and r['digest']==shared_run.digest(worlds) and r['source']==_sources())
    for i,w in enumerate(worlds):
        s = r['seed']+i
        cmds = np.random.default_rng([s,108007]).integers(2,size=STEPS,dtype='u1')
        _check(w['inputs']==grid._hash(_field(s),_scenes(s,108006,1)[0],cmds))
        for entry in w['graphs'].values():
            nodes = entry['nodes']
            _check(0<=entry['root']<3+len(nodes))
            for j,(a,*edges) in enumerate(nodes):
                _check(a in (grid.MIDDLE,grid.CMD,0,1,2) and len(edges)==3 and
                       0<=min(edges)<=max(edges)<j+3)
    for k,v in _stats(worlds).items():
        _check(r[k]==v)
