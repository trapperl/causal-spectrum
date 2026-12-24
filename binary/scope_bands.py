"""106. Can one learned graph operate across three hidden motion regions?"""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import lag_core
import next_hidden
import reach_branch as graph
import scope_state
import shared_run

SIDE, STEPS = 64, 32
METHODS = ('local','free','global','shift','known')
METRICS = ('motion','interior','boundary','cross','last')


def _check(ok):
    if not ok:
        raise ValueError('Invalid bands record')


def _layout(seed):
    rng = np.random.default_rng([seed,106001])
    lengths = 3+rng.multinomial(28,np.full(12,1/12))
    while True:
        codes = np.concatenate([rng.permutation([-1,0,1]) for _ in range(4)])
        if (codes!=np.roll(codes,1)).all():
            return np.roll(np.repeat(codes,lengths),rng.integers(SIDE))


def _truth(frame,cmd,layout):
    # Code -1 reverses the command, 0 falls straight, +1 follows it.
    direction = (2*cmd.astype(int)[:,None]-1)*layout[None]
    change = np.roll(layout,-1)!=layout
    output = frame.copy()
    events = []
    for dx in (-1,0,1):
        mobile = (direction==dx)[:,:,None] & (frame==1)
        leave = mobile & (np.roll(frame,(-1,-dx),axis=(1,2))==0)
        output[leave] = 0
        output[np.roll(leave,(1,dx),axis=(1,2))] = 1
        events.append(leave & change[None,:,None])
    _check((output.sum((1,2))==frame.sum((1,2))).all())
    return output,events


def _train(seed,layout):
    start = grid._scenes(seed,106002,1)
    bits = np.random.default_rng([seed,106003]).integers(2,size=4,dtype='u1')
    actions = np.column_stack([bits,1-bits]).ravel()
    states = [start]
    for cmd in actions:
        states.append(_truth(states[-1],cmd.reshape(1),layout)[0])
    return grid._window(np.vstack(states[:-1]),actions),np.vstack(states[1:]).ravel()


def _counts(x,y):
    # Group by observed command, symbol and absolute row. No hidden labels.
    rows = np.arange(len(x))//SIDE%SIDE
    group = ((x[:,grid.CMD].astype(int)*3+x[:,grid.MIDDLE])*SIDE+rows)
    values = x[:,:grid.CMD].T
    hist = np.empty((grid.CMD,6*SIDE,3,3),np.int32)
    base = 9*group+y
    for j,series in enumerate(values):
        hist[j] = np.bincount(base+3*series,minlength=6*SIDE*9).reshape(-1,3,3)
    return hist.reshape(grid.CMD,2,3,SIDE,3,3)


def _choose(hist):
    # 095's integer score for a single next question.
    n = hist.astype('i8')
    scores = ((n*(n-1)).sum(-1)*lag_core.SCALE//(n.sum(-1)+1)).sum(-1)
    return np.argmax(scores,axis=0).astype('u1')


def _known(layout):
    # A diagnostic alone knows the active displacement at each possible source.
    result = np.zeros((2,3,SIDE),'u1')
    for bit in (0,1):
        d = (2*bit-1)*layout
        result[bit,0] = grid.MIDDLE-13-np.roll(d,1)
        result[bit,1] = grid.MIDDLE+13+d
    return result


def _features(x,route):
    # Retain current symbol, command and the byte at the empirical best address.
    features = np.zeros_like(x)
    r = np.arange(len(x))
    features[:,0] = x[r,route[x[:,-1],x[:,grid.MIDDLE],r//SIDE%SIDE]]
    features[:,grid.MIDDLE] = x[:,grid.MIDDLE]
    features[:,-1] = x[:,-1]
    return features


def _fit(x,y,seed):
    h = _counts(x,y)
    local = _choose(h)
    glob = np.broadcast_to(_choose(h.sum(3,keepdims=True)),local.shape).copy()
    a,b = _features(x,local),_features(x,glob)
    main = scope_state.fit(a,y,seed)
    return dict(local=(main,local),free=(graph.learn(a,y,seed),local),
                **{'global':(scope_state.fit(b,y,seed),glob)},
                shift=(main,np.roll(local,SIDE//2,axis=2)))


def _step(rule,route,frame,cmd):
    rows,cols = np.indices((SIDE,SIDE))
    batch = np.arange(len(frame))[:,None,None]
    addr = route[cmd[:,None,None],frame,rows]
    dy,dx = np.divmod(addr.astype(int),grid.WIDTH)
    v = frame[batch,(rows+dy-6)%SIDE,(cols+dx-6)%SIDE]
    fields = {0:v,grid.CMD:cmd[:,None,None],grid.MIDDLE:frame}
    z = graph.apply(rule,fields.__getitem__)
    return np.broadcast_to(z,frame.shape)


def _lock(models,test,cmds):
    paths = {}
    for name,(rule,route) in models.items():
        states = [test]
        for c in cmds:
            states.append(_step(rule,route,states[-1],c))
        p = np.stack(states)
        p.setflags(write=False)
        paths[name] = p
    return paths


def _score(test,cmds,layout,paths):
    # Only the two rows touching each interface are boundary rows.
    edge = (layout!=np.roll(layout,1)) | (layout!=np.roll(layout,-1))
    masks = [np.ones((SIDE,1),bool),~edge[:,None],edge[:,None]]
    truth,events = [test],[]
    for cmd in cmds:
        scene,moves = _truth(truth[-1],cmd,layout)
        events.append(moves)
        truth.append(scene)
    real = np.stack(truth)
    active = real[:-1]!=real[1:]
    moves = np.stack(events)
    scores = {}
    for k,path in paths.items():
        good = path==real
        hit = active & good[:-1] & good[1:]
        union = active | (path[:-1]!=path[1:])
        # A crossing requires both endpoints correct at both times.
        right = good[:-1] & good[1:]
        crossed = sum(int((moves[:,j] & right & np.roll(right,(-1,-dx),axis=(2,3))).sum())
                      for j,dx in enumerate((-1,0,1)))
        pairs = [[int((hit&m).sum()),int((union&m).sum())] for m in masks]
        pairs.extend([[crossed,int(moves.sum())],[int(hit[-1].sum()),int(union[-1].sum())]])
        scores[k] = dict(counts=pairs,errors=(~good).sum((0,2,3)).tolist(),path=grid._hash(path))
    return dict(truth=grid._hash(real),scores=scores,active=int(active.sum()))


def _trial(seed):
    layout = _layout(seed)
    x,y = _train(seed,layout)
    models = _fit(x,y,seed)
    start = np.repeat(grid._scenes(seed,106004,1),2,axis=0)
    bits = np.random.default_rng([seed,106005]).integers(2,size=STEPS,dtype='u1')
    cmds = np.column_stack([bits,1-bits])
    paths = _lock(models,start,cmds)
    known = _known(layout)
    paths.update(_lock({'known':(models['local'][0],known)},start,cmds))
    learned = models['local'][1]
    graphs = {n:dict(root=r,nodes=a.tolist()) for n,((r,a),_) in models.items() if n!='shift'}
    return dict(inputs=grid._hash(x,y,start,cmds),route=learned.tolist(),
                global_route=models['global'][1][:,:,0].tolist(),graphs=graphs,
                correct=int((learned[:,:2]==known[:,:2]).sum()),**_score(start,cmds,layout,paths))


def _stats(worlds):
    n = len(worlds)
    stats,values = {},{}
    for k in METHODS:
        rows = [w['scores'][k] for w in worlds]
        pairs = np.asarray([r['counts'] for r in rows])
        _check(pairs.shape==(n,5,2) and pairs.dtype.kind=='i' and pairs.min()>=0)
        hits,total = pairs.transpose(2,0,1)
        _check((total>0).all() and (hits<=total).all() and (pairs[:,0]==pairs[:,1]+pairs[:,2]).all()
               and (total[:,0]<=2*STEPS*SIDE**2).all() and (total[:,-1]<=2*SIDE**2).all())
        _check(all(total[j,3]==w['scores']['local']['counts'][3][1] for j,w in enumerate(worlds)))
        rates = hits/total
        values[k] = rates
        errors = np.asarray([r['errors'] for r in rows])
        _check(errors.shape==(n,2) and errors.min()>=0 and errors.max()<=STEPS*SIDE**2)
        stats[k] = dict(zip(METRICS,rates.mean(0).tolist()),exact_paths=int((errors==0).sum()))
    paired = {k:{m:next_hidden._paired(values['local'][:,j]-values[k][:,j])
                 for j,m in enumerate(METRICS)} for k in METHODS[1:]}
    def win(m):
        return all(paired[k][m]['supported'] for k in ('global','shift'))
    activity = float(np.mean([w['active'] for w in worlds])/(2*STEPS*SIDE**2))
    main = stats['local']
    crossings = sum(w['scores']['local']['counts'][3][1] for w in worlds)
    decision = dict(exposure=activity>=.05 and crossings>=n*100,
                    interior=main['interior']>=.95 and win('interior'),
                    boundary=main['boundary']>=.95 and win('boundary'),
                    crossing=main['cross']>=.95 and win('cross'),
                    terminal=main['last']>=.90 and win('last'),
                    exact=main['exact_paths']>=.80*2*n)
    decision['passed'] = all(decision.values())
    return dict(summary=stats,paired=paired,activity=activity,crossings=crossings,
                addresses=sum(w['correct'] for w in worlds),possible=4*SIDE*n,decision=decision)


def _source():
    return sha256(Path(scope_state.__file__).read_bytes()).hexdigest()


def run(seed,pilot=False):
    worlds = [_trial(seed+i) for i in range(2 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,source=_source(),
                evidence=shared_run.digest(worlds),**_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(len(worlds)==(2 if r['pilot'] else 24) and r['source']==_source()
           and r['evidence']==shared_run.digest(worlds))
    for i,w in enumerate(worlds):
        route = np.array(w['route'])
        known = _known(_layout(r['seed']+i))
        _check(route.shape==known.shape and route.min()>=0 and route.max()<grid.CMD
               and (route[:,:2]==known[:,:2]).sum()==w['correct'])
        for entry in w['graphs'].values():
            _check(0<=entry['root']<3+len(entry['nodes']))
            for j,(addr,*edges) in enumerate(entry['nodes']):
                _check(addr in (0,grid.CMD,grid.MIDDLE) and min(edges)>=0 and max(edges)<j+3)
    for k,v in _stats(worlds).items():
        _check(r[k]==v)
