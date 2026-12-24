"""096. Search every translated cell, then transfer the learned rule to a bigger torus."""
import numpy as np

import extend_inputs as hop
import lag_core
import lag_sand
import next_hidden
import shared_run


SIDE = 64
VECTORS = ((0,11),(7,4),(-8,13))
METHODS = ('field','window','oracle')
METRICS = ('motion','action_pair','probe_pair','terminal')
# None denotes the command. Offset coordinates use the shortest signed displacement.
FIELD = [(y,x) for y in range(-32,32) for x in range(-32,32)] + [None]
WINDOW = [p for p in FIELD if p is None or max(map(abs,p))<=6]


def _check(ok):
    if not ok:
        raise ValueError('Invalid field study record')


def _oracle(v):
    return [(0,0),None]+[(k*v[0],k*v[1]) for k in (-1,-2,1,2)]


def _read(frame,cmd,position):
    if position is None:
        return np.broadcast_to(cmd[:,None,None],frame.shape)
    y,x = position
    return np.roll(frame,(-y,-x),axis=(1,2))


def _samples(seed,i,train,cmd):
    # Draw paired centers once and share them across both searches.
    indices = np.random.default_rng([seed,96003,i]).choice(train.size//2,4096,replace=False)
    first = indices+(indices//SIDE**2)*SIDE**2
    rows = np.column_stack([first,first+SIDE**2]).ravel()
    board,y,x = np.unravel_index(rows,train.shape)
    padded = np.pad(train,((0,0),(32,31),(32,31)),mode='wrap')
    windows = np.lib.stride_tricks.sliding_window_view(padded,(SIDE,SIDE),axis=(1,2))
    a = np.empty((len(rows),len(FIELD)),np.uint8)
    a[:,:-1] = windows[board,y,x].reshape(len(rows),-1)
    a[:,-1] = cmd[board]
    return rows,a


def _compile(model,width):
    # Exactly the same integer prefix voter as 095. Exhaustively cache its decisions.
    key = np.arange(3**width)
    queries = np.empty((len(key),width),'u1')
    for col in reversed(range(width)):
        queries[:,col] = key%3
        key //= 3
    return model.predict(queries)


def _fit(seed,i,train,cmd,stride):
    ex = lag_core.Experiment('cpu')
    y = hop._reference(train,cmd,stride).ravel()
    rows,sample = _samples(seed,i,train,cmd)
    chosen = {}
    for k,space in [('field',FIELD),('window',WINDOW)]:
        a = sample if k=='field' else sample[:,[FIELD.index(p) for p in space]]
        chosen[k] = [space[j] for j in ex.select(a,y[rows],10,seed+i)]
    del sample
    chosen['oracle'] = _oracle(stride)
    rules,description = {},{}
    for k,positions in chosen.items():
        x = np.column_stack([_read(train,cmd,p).ravel() for p in positions])
        width = len(positions)
        model = ex.fit(k,x,y,lag_sand._groups(list(range(width))),3)
        lut = _compile(model,width)
        rules[k] = positions,lut
        r = ex.records[k]
        description[k] = dict(positions=[list(p) if p else None for p in positions],
                              model_bytes=r['stored_bytes'],table_bytes=lut.nbytes,
                              model_sha256=r['model']['sha256'],table_sha256=hop._hash(lut))
    return rules,description


def _step(rule,x,cmd):
    positions,lut = rule
    keys = np.zeros(x.shape,'i4')
    for p in positions:
        keys *= 3
        keys += _read(x,cmd,p)
    return lut[keys]


def _worlds(seed,n,side,horizon):
    rng = np.random.default_rng([seed,96002])
    rate = rng.integers(22,39,size=(n,1,1))
    draws = rng.integers(100,size=(n,side,side))
    boards = (draws<rate).astype('u1') + 2*(draws>=96).astype('u1')
    commands = np.random.default_rng([seed,96004]).integers(2,size=(horizon,n),dtype='u1')
    return boards,commands


def _probes(boards,stride):
    # One matched pair per signed offset and board. Exactly one changed cell per pair.
    n,s,_ = boards.shape
    c = s//2
    frames = np.tile(boards[:,None,None],(1,4,2,1,1))
    frames[:,:,:,c,c] = 1
    for j,k in enumerate((-1,-2,1,2)):
        for t in (1,2):
            y,x = (c+t*np.sign(k)*d for d in stride)
            frames[:,j,:,y,x] = 0
        frames[:,j,1,c+k*stride[0],c+k*stride[1]] = 2
    return frames.reshape(n*8,s,s),np.repeat(np.tile(np.array([0,1],'u1'),n),4)


def _roll(step,boards,commands):
    states = [boards]
    for cmd in commands:
        states.append(step(states[-1],cmd))
    return np.stack(states)


def _lock(rules,boards,commands,queries):
    start,cmd = hop._paired(boards)
    twins,actions = queries
    c = boards.shape[1]//2
    out = {}
    for k,rule in rules.items():
        pair = _step(rule,start,cmd)
        probes = _step(rule,twins,actions)[:,c,c].copy()
        path = _roll(lambda x,a: _step(rule,x,a),boards,commands)
        for arr in pair,probes,path:
            arr.setflags(write=False)
        out[k] = pair,probes,path
    return out


def _score(stride,boards,commands,queries,pred):
    n,s,_ = boards.shape
    c = s//2
    start,cmd = hop._paired(boards)
    pair = hop._reference(start,cmd,stride)
    probes = hop._reference(*queries,stride)[:,c,c].reshape(n,4,2)
    _check((probes==[0,1]).all())
    path = _roll(lambda x,a: hop._reference(x,a,stride),boards,commands)
    changed = start!=pair
    sensitive = pair[::2]!=pair[1::2]
    moving = path[-2]!=path[-1]

    def counts(mask):
        return mask.reshape(n,-1).sum(1)

    columns = [counts(changed),counts(sensitive),counts(moving)]
    for k in METHODS:
        guess,twin,roll = pred[k]
        ok = guess==pair
        hits = (twin.reshape(n,4,2)==probes).all(2)
        right = (roll[-2]==path[-2]) & (roll[-1]==path[-1])
        columns.extend([counts(ok & changed),counts(changed | (guess!=start)),
                        counts(sensitive & ok[::2] & ok[1::2]),counts(hits),
                        counts(moving & right),counts(moving | (roll[-2]!=roll[-1])),
                        counts(roll[1:].transpose(1,0,2,3)!=path[1:].transpose(1,0,2,3))])
    return dict(counts=np.stack(columns,axis=1).tolist(),truth_sha256=hop._hash(pair,probes,path),
                forecast_sha256={k:hop._hash(*pred[k]) for k in METHODS})


def _stats(r):
    n,side = r['boards'],r['side']
    size = side**2
    values,by_law = [],[]
    for law,v in zip(r['laws'],VECTORS,strict=True):
        raw = np.asarray(law['counts'])
        _check(raw.shape==(n,24) and raw.dtype.kind=='i' and raw.min()>=0)
        activity,sensitive,last = raw[:,:3].T[:,:,None]
        _check(all((a>0).all() for a in (activity,sensitive,last)) and
               (sensitive<=size).all() and (last<=size).all())
        hit,union,both,probe,exact,total,errors = raw[:,3:].reshape(n,3,7).transpose(2,0,1)
        _check((hit<=activity).all() and (activity<=union).all() and (union<=2*size).all()
               and (both<=sensitive).all() and (probe<=4).all() and not probe[:,1].any()
               and (exact<=last).all() and (last<=total).all() and (total<=size).all()
               and (errors<=size*r['steps']).all())
        model = law['models']
        for k,space,width in [('field',FIELD,10),('window',WINDOW,10),('oracle',_oracle(v),6)]:
            pos = [tuple(p) if p else None for p in model[k]['positions']]
            _check(len(set(pos))==len(pos)==width and all(p in space for p in pos)
                   and model[k]['table_bytes']==3**width and model[k]['model_bytes']>0)
        selected = model['field']['positions']
        recovered = all((list(p) if p else None) in selected for p in _oracle(v))
        scores = np.stack([hit/union,both/sensitive,probe/4,exact/total])
        values.append(scores)
        by_law.append(dict(stride=list(v),recovered=recovered,
                           activity=float(activity.mean()/(2*size)),
                           sensitivity=float(sensitive.mean()/size),last_activity=float(last.mean()/size),
                           rollout_errors=dict(zip(METHODS,errors.sum(0).tolist())),
                           **{k:_compare(m) for k,m in zip(METRICS,scores,strict=True)}))
    combined = {k:_compare(m) for k,m in zip(METRICS,np.mean(values,axis=0),strict=True)}
    decision = dict(recovery=all(v['recovered'] for v in by_law),
                    exposure=all(min(v['activity'],v['sensitivity'],v['last_activity'])>=.05
                                 for v in by_law))
    for k in METRICS:
        pairs = combined[k]['paired']
        o = pairs['oracle']
        decision[k] = (all(v[k]['mean']['field']>=.90 for v in by_law)
                       and pairs['window']['supported'] and o['gain']-2*o['se']>-.02)
    decision['passed'] = all(decision.values())
    return dict(per_law=by_law,overall=combined,decision=decision)


def _compare(scores):
    return dict(mean={k:float(v.mean()) for k,v in zip(METHODS,scores.T,strict=True)},
                paired={k:next_hidden._paired(scores[:,0]-scores[:,j])
                        for j,k in enumerate(METHODS) if j})


def _plan(pilot):
    return dict(training_boards=12 if pilot else 64,boards=4 if pilot else 24,
                side=96 if pilot else 128,steps=4 if pilot else 16)


def run(seed,pilot=False):
    cfg = _plan(pilot)
    train,cmd = hop._paired(hop._scenes(seed,96001,cfg['training_boards']))
    fits = [_fit(seed,i,train,cmd,v) for i,v in enumerate(VECTORS)]
    boards,commands = _worlds(seed,cfg['boards'],cfg['side'],cfg['steps'])
    queries = [_probes(boards,v) for v in VECTORS]
    # Freeze all predicted transfers and probes before computing any test label.
    predictions = [_lock(rules,boards,commands,q) for (rules,_),q in zip(fits,queries,strict=True)]
    laws = [dict(models=m,**_score(v,boards,commands,q,p))
            for (_,m),v,q,p in zip(fits,VECTORS,queries,predictions,strict=True)]
    r = dict(seed=seed,pilot=pilot,laws=laws,**cfg,training_sha256=hop._hash(train,cmd),
             evaluation_sha256=hop._hash(boards,commands))
    r.update(_stats(r))
    return r


def verify(result):
    r = result
    _check(all(r[k]==v for k,v in _plan(r['pilot']).items()))
    train,cmd = hop._paired(hop._scenes(r['seed'],96001,r['training_boards']))
    boards,commands = _worlds(r['seed'],r['boards'],r['side'],r['steps'])
    _check(r['training_sha256']==hop._hash(train,cmd)
           and r['evaluation_sha256']==hop._hash(boards,commands))
    for law in r['laws']:
        digests = [law['truth_sha256'],*law['forecast_sha256'].values()]
        for k in METHODS:
            digests.extend([law['models'][k][a] for a in ('model_sha256','table_sha256')])
        _check(set(law['forecast_sha256'])==set(METHODS)
               and all(len(h)==64 and int(h,16)>=0 for h in digests))
    for k,v in _stats(r).items():
        _check(shared_run.digest(v)==shared_run.digest(r[k]))
