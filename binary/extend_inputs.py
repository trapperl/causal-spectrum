"""095. Discover the addresses of unseen jump laws from paired observations."""
from hashlib import sha256
from math import isclose
import re

import numpy as np

import frontier_flow as flow
import lag_sand
import next_hidden as hidden
import shared_run


# Independent train/test boards, shared across separately fitted geometries.
SIZES = dict(smoke=(8,4),pilot=(16,8),full=(64,24))
SIDE, RADIUS, CENTERS = 64, 6, 16
WIDTH = 2*RADIUS+1
CMD = WIDTH**2
MIDDLE = CMD//2
VECTORS = ((0,2),(2,1),(1,-3))
METHODS = ('learned','old','random','oracle')
METRICS = ('motion','action_pair','probe_pair')
# Per board: changed cells and sensitive command pairs, then for each
# method movement hits, union, action-pair hits, four matched intervention hits.
FIELDS = 3+4


def _check(ok,field):
    if not ok:
        raise ValueError('Invalid input discovery '+field)


def _hash(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def _scenes(seed,stream,n):
    rng = np.random.default_rng([seed,stream])
    rate = rng.integers(22,39,size=(n,1,1))
    draws = rng.integers(100,size=(n,SIDE,SIDE))
    return ((draws<rate).astype('u1') + 2*(draws>=96).astype('u1'))


def _reference(x,cmd,stride):
    """Simultaneous jumps on a torus. Only midpoint and landing must be empty."""
    out = x.copy()
    for bit,sign in enumerate((-1,1)):
        dy,dx = (sign*v for v in stride)
        free = x==0
        middle = np.roll(free,(-dy,-dx),axis=(1,2))
        landing = np.roll(free,(-2*dy,-2*dx),axis=(1,2))
        jump = (x==1) & middle & landing & (cmd==bit)[:,None,None]
        out[jump] = 0
        out[np.roll(jump,(2*dy,2*dx),axis=(1,2))] = 1
    return out


def _paired(boards):
    return np.repeat(boards,2,axis=0),np.tile(np.array([0,1],'u1'),len(boards))


def _window(boards,cmd,centers=None):
    """All observed bytes within radius six, row-major, and the command."""
    pad = np.pad(boards,((0,0),(RADIUS,RADIUS),(RADIUS,RADIUS)),mode='wrap')
    windows = np.lib.stride_tricks.sliding_window_view(pad,(WIDTH,WIDTH),axis=(1,2))
    if centers is not None:
        windows = windows[np.arange(len(boards))[:,None],centers[:,:,0],centers[:,:,1]]
    x = np.empty((len(boards),windows.size//(len(boards)*CMD),CMD+1),'u1')
    x[:,:,:CMD] = windows.reshape(len(boards),-1,CMD)
    x[:,:,CMD] = cmd[:,None]
    return x.reshape(-1,CMD+1)


def _address(dy,dx):
    _check(max(abs(dx),abs(dy))<=RADIUS,'outside window')
    return int(MIDDLE+dy*WIDTH+dx)


def _old():
    # Translate the ten 081 positions from its 64-column raster to this window.
    out = []
    for col in flow.FIT_ORDER:
        if col==lag_sand.N:
            out.append(CMD)
        else:
            dy,dx = divmod(col-lag_sand.N//2+SIDE//2,SIDE)
            out.append(_address(dy,dx-SIDE//2))
    return out


def _oracle(stride):
    # The four probe columns follow this same order.
    y,x = stride
    return [MIDDLE,CMD]+[_address(k*y,k*x) for k in (-1,-2,1,2)]


def _random(seed,i):
    # Retain 081's center and command ranks. Other positions are sampled
    # uniformly without replacement, and may hit useful inputs by chance.
    rng = np.random.default_rng([seed,95004,i])
    candidates = iter(rng.permutation(np.delete(np.arange(CMD),MIDDLE)))
    return [j if j in (CMD,MIDDLE) else int(next(candidates)) for j in _old()]


def _sample(seed,i,n):
    # Train on both commands from each of 4096 paired addresses.
    rng = np.random.default_rng([seed,95003,i])
    ids = rng.choice(n*SIDE**2,4096,replace=False)
    left = ids+(ids//SIDE**2)*SIDE**2
    return np.column_stack([left,left+SIDE**2]).ravel()


def _fit(ex,seed,i,x,y,n):
    rows = _sample(seed,i,n)
    chosen = list(map(int,ex.select(x[rows],y[rows],10,seed+i)))
    _check(len(set(chosen))==len(chosen)==10,'search')
    layouts = dict(learned=chosen,old=_old(),random=_random(seed,i))
    models = {k:ex.fit(f'hop{i}_'+k,x,y,lag_sand._groups(cols),3)
              for k,cols in layouts.items()}
    return chosen,models


def _probes(boards,seed,i,stride):
    """Sixteen disjoint centers per board. Toggle one distant wall per window.

    Probe order is negative midpoint, negative destination, positive midpoint,
    positive destination. Each center's 13x13 window sees only its own toggle.
    """
    n = len(boards)
    rng = np.random.default_rng([seed,95005,i])
    base = np.indices((4,4)).reshape(2,-1).T*16
    sites = base[None]+rng.integers(16,size=(n,1,2))
    b = np.arange(n)[:,None]
    y,z = sites.transpose(2,0,1)
    variants = np.empty((n,4,2,SIDE,SIDE),'u1')
    for j,k in enumerate((-1,-2,1,2)):
        sign = -1 if k<0 else 1
        dy,dx = (sign*t for t in stride)
        frame = boards.copy()
        frame[b,y,z] = 1
        for step in (1,2):
            frame[b,(y+step*dy)%SIDE,(z+step*dx)%SIDE] = 0
        variants[:,j,0] = frame
        frame[b,(y+k*stride[0])%SIDE,(z+k*stride[1])%SIDE] = 2
        variants[:,j,1] = frame
    frames = variants.reshape(-1,SIDE,SIDE)
    centers = np.repeat(sites,8,axis=0)
    cmd = np.tile(np.repeat(np.array([0,1],'u1'),4),n)
    return frames,cmd,centers


def _lock(models,x,probes):
    """No transition, target or diagnostic mask is used to obtain predictions."""
    frames,cmd,centers = probes
    query = _window(frames,cmd,centers)
    outputs = {}
    for k,model in models.items():
        pair = model.predict(x).reshape(-1,2,SIDE,SIDE)
        twin = model.predict(query).reshape(-1,4,2,CENTERS)
        pair.setflags(write=False)
        twin.setflags(write=False)
        outputs[k] = pair,twin
    return outputs


def _score(start,cmd,probes,stride,outputs):
    n = len(start)//2
    frames,actions,centers = probes
    pair = _reference(start,cmd,stride).reshape(n,2,SIDE,SIDE)
    seen = _reference(frames,actions,stride)
    twin = seen[np.arange(len(frames))[:,None],centers[:,:,0],centers[:,:,1]]
    twin = twin.reshape(n,4,2,CENTERS)
    _check((twin[:,:,0]==0).all() and (twin[:,:,1]==1).all(),'matched interventions')
    source = start.reshape(pair.shape)
    changed = source!=pair
    sensitive = pair[:,0]!=pair[:,1]
    cols = [changed.sum((1,2,3)),sensitive.sum((1,2))]
    for k in METHODS:
        pred,diagnostic = outputs[k]
        ok = pred==pair
        cols.extend([(ok & changed).sum((1,2,3)),
                     (changed | (pred!=source)).sum((1,2,3)),
                     (ok.all(1) & sensitive).sum((1,2))])
        cols.extend((diagnostic==twin).all(2).sum(2).T)
    return np.stack(cols,axis=1).tolist(),_hash(pair,twin)


def _compare(scores):
    return dict(mean={k:float(v.mean()) for k,v in zip(METHODS,scores.T,strict=True)},
                paired={k:hidden._paired(scores[:,0]-scores[:,i])
                        for i,k in enumerate(METHODS) if i})


def _stats(r,scored):
    n = r['boards']
    reports,values = [],[]
    for i,(record,stride) in enumerate(zip(r['laws'],VECTORS,strict=True)):
        raw = np.asarray(record['counts'])
        _check(raw.shape==(n,2+FIELDS*len(METHODS)) and raw.dtype.kind=='i'
               and raw.min()>=0 and raw.max()<=2*SIDE**2,'count shape')
        activity = raw[:,0:1]
        sensitive = raw[:,1:2]
        arr = raw[:,2:].reshape(n,len(METHODS),FIELDS)
        hit,union,both = arr[:,:,:3].transpose(2,0,1)
        probe = arr[:,:,3:]
        _check((activity>0).all() and (activity%2==0).all() and (sensitive>0).all()
               and (sensitive<=SIDE**2).all() and (hit<=activity).all()
               and (union>=activity).all() and (both<=sensitive).all()
               and (probe<=CENTERS).all() and not probe[:,1].any(),'score bounds')
        chosen = record['selected']
        required = _oracle(stride)
        covered = [k in chosen for k in required]
        for j,k in enumerate(required[2:]):
            for col,layout in enumerate([chosen,_old(),_random(r['seed'],i),required]):
                if k not in layout:
                    _check(not probe[:,col,j].any(),'impossible intervention hit')
        metrics = np.stack([hit/union,both/sensitive,probe.mean(2)/CENTERS])
        values.append(metrics)
        reports.append(dict(stride=list(stride),required=required,covered=covered,
                            recovered=all(covered),positions=[None if k==CMD else
                            [k//WIDTH-RADIUS,k%WIDTH-RADIUS] for k in chosen],
                            activity=float(activity.mean()/(2*SIDE**2)),
                            sensitive=float(sensitive.mean()/SIDE**2),
                            probe_by_offset={k:v.mean(0).tolist() for k,v in
                                             zip(METHODS,probe.transpose(1,0,2)/CENTERS,strict=True)},
                            **{k:_compare(v) for k,v in zip(METRICS,metrics,strict=True)}))
    # Average laws within each original test board before forming paired effects.
    pooled = {k:_compare(v) for k,v in zip(METRICS,np.mean(values,axis=0),strict=True)}
    decision = None
    if scored:
        decision = dict(exposure=all(min(d['activity'],d['sensitive'])>=.05 for d in reports))
        for k in METRICS:
            pairs = pooled[k]['paired']
            oracle = pairs['oracle']
            decision[k] = (all(d[k]['mean']['learned']>=.90 for d in reports)
                           and all(pairs[control]['supported'] for control in ('old','random'))
                           and oracle['gain']-2*oracle['se']>-.02)
        decision['passed'] = all(decision.values())
        decision['all_inputs_recovered'] = all(d['recovered'] for d in reports)
    return dict(per_law=reports,overall=pooled,decision=decision)


def _evidence(r):
    return shared_run.digest({k:r[k] for k in ('training_sha256','evaluation_sha256','laws')})


def run(stage,seed,ex):
    count,n = SIZES[stage]
    boards = _scenes(seed,95001,count)
    train,cmd = _paired(boards)
    x = _window(train,cmd)
    models,records = [],[]
    for i,stride in enumerate(VECTORS):
        y = _reference(train,cmd,stride).ravel()
        selected,group = _fit(ex,seed,i,x,y,count)
        group['oracle'] = ex.fit(f'hop{i}_oracle',x,y,lag_sand._groups(_oracle(stride)),3)
        models.append(group)
        records.append(dict(selected=selected,training_target_sha256=_hash(y)))
    del x
    # Independent scenes are opened only after every learner has finished fitting.
    test = _scenes(seed,95002,n)
    _check(len({_hash(b) for b in [*boards,*test]})==count+n,'distinct scenes')
    start,command = _paired(test)
    x = _window(start,command)
    probes = [_probes(test,seed,i,v) for i,v in enumerate(VECTORS)]
    locked = [_lock(g,x,p) for g,p in zip(models,probes,strict=True)]
    for data,stride,query,predictions in zip(records,VECTORS,probes,locked,strict=True):
        counts,truth = _score(start,command,query,stride,predictions)
        data.update(counts=counts,truth_sha256=truth,probe_sha256=_hash(*query),
                    prediction_sha256={k:_hash(*v) for k,v in predictions.items()})
    r = dict(seed=seed,boards=n,training_boards=count,side=SIDE,
             train=count*2*SIDE**2,test=n*(2*SIDE**2+8*CENTERS),
             training_sha256=_hash(boards),evaluation_sha256=_hash(test),laws=records)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,r,models,selection):
    """Check seeds, addresses, score totals, model layouts and paired conclusions."""
    count,n = SIZES[stage]
    _check((r['seed'],r['boards'],r['training_boards'],r['side'])==(seed,n,count,SIDE)
           and r['train']==count*2*SIDE**2 and r['test']==n*(2*SIDE**2+8*CENTERS)
           and len(r['laws'])==len(selection)==len(VECTORS),'layout')
    _check(r['evidence_sha256']==_evidence(r),'evidence')
    test = _scenes(seed,95002,n)
    _check(r['training_sha256']==_hash(_scenes(seed,95001,count))
           and r['evaluation_sha256']==_hash(test),'scenes')
    _check(set(models)=={f'hop{i}_'+k for i in range(len(VECTORS)) for k in METHODS},
           'models')
    for i,(record,stride) in enumerate(zip(r['laws'],VECTORS,strict=True)):
        selected = record['selected']
        _check(len(selected)==len(set(selected))==10 and min(selected)>=0
               and max(selected)<=CMD and all(type(v) is int for v in selected)
               and selection[i]==dict(seed=seed+i,rows=8192,candidates=CMD+1,
                                      selected=selected),'discovered addresses')
        _check(record['probe_sha256']==_hash(*_probes(test,seed,i,stride))
               and set(record['prediction_sha256'])==set(METHODS)
               and all(re.fullmatch('[a-f0-9]{64}',v) for v in
                       [record['truth_sha256'],record['training_target_sha256'],
                        *record['prediction_sha256'].values()]),'probe or prediction trace')
        layouts = dict(learned=selected,old=_old(),random=_random(seed,i),oracle=_oracle(stride))
        for k,order in layouts.items():
            m = models[f'hop{i}_'+k]
            layout = m['model']
            width = len(order)
            _check(m['train']==r['train'] and m['score_rows']==r['test'] and
                   m['vote_entries']==r['test']*3 and m['target_bytes']==[0,1,2] and
                   m['input_width']==CMD+1 and m['input_columns']==sorted(order) and
                   m['stored_bytes']==layout['parameter_bytes']+2*width+3 and
                   layout['alphabet']==layout['classes']==3 and
                   layout['columns']==layout['tables']==width and
                   0<layout['rows']<=sum(3**k for k in range(1,width+1)) and
                   layout['parameter_bytes']==40+8*width+width*(width+1)+20*layout['rows'],
                   'model size or addresses')

    def match(a,b):
        if isinstance(b,dict):
            _check(a.keys()==b.keys(),'summary fields')
            for k,v in b.items():
                match(a[k],v)
        elif isinstance(b,list):
            for x,y in zip(a,b,strict=True):
                match(x,y)
        elif isinstance(b,float):
            _check(isclose(a,b,rel_tol=0,abs_tol=1e-12),'comparison')
        else:
            _check(type(a)==type(b) and a==b,'decision or address')
    for k,v in _stats(r,stage=='full').items():
        match(r[k],v)
