"""094. Infer a spatial rule table from simultaneous interacting materials."""
from base64 import b64encode, b64decode
from hashlib import sha256
from math import isclose
import re

import numpy as np

import expand_switch as switch
import frontier_flow as flow
import next_hidden as hidden
import shared_run


# 081 training boards, independent hidden fields, calibration transitions.
SIZES = dict(smoke=(16,6,16),pilot=(32,8,24),full=(128,24,32))
SIDE,H = flow.SIDE,8
METHODS = ('local','global','row','shifted','known')
WIDTH = 5+5*len(METHODS)


def _check(ok,msg):
    if not ok:
        raise ValueError('Invalid mixed '+msg)


def _public(seed,stream,n,steps):
    rng = np.random.default_rng([seed,stream])
    x = (rng.integers(100,size=(n,SIDE,SIDE))<32).astype('u1')
    x[rng.integers(100,size=x.shape)==0] = 2
    x[:,[0,-1]] = 2
    x[:,:,[0,-1]] = 2
    rain = rng.integers(4,size=(steps,n,SIDE-2))==0
    first = rng.integers(2,size=(steps//2,n),dtype='u1')
    cmd = np.stack([first,1-first],axis=1).reshape(steps,n)
    return x,rain,cmd


def _laws(seed,n):
    # The row boundaries and law labels are hidden. No separator walls.
    rng = np.random.default_rng([seed,94003])
    out = np.zeros((n,SIDE),np.uint8)
    for i in range(n):
        lengths = 6+rng.multinomial(SIDE-2-6*12,np.full(12,1/12))
        codes = np.concatenate([rng.permutation(3) for _ in range(4)])
        for j in (3,6,9):
            if codes[j]==codes[j-1]:
                codes[j],codes[j+1] = codes[j+1],codes[j]
        out[i,1:-1] = np.repeat(codes,lengths)
    return out


def _reference(source,cmd,laws):
    """Scorer only. All grains read the same board and use the law at departure."""
    empty,grain = source==0,source==1
    below = np.roll(empty,-1,axis=1)
    drop = grain & below
    exits,enters = drop.copy(),np.roll(drop,1,axis=1)
    sides = []
    for bit,d in enumerate((-1,1)):
        can = (laws!=2) & ((laws^cmd[:,None])==bit)
        slide = grain & ~below & np.roll(empty & below,-d,axis=2) & can[:,:,None]
        exits |= slide
        enters |= np.roll(slide,(1,d),axis=(1,2))
        sides.append(slide)
    _check(np.array_equal(exits.sum((1,2)),enters.sum((1,2))) and
           not (enters & ~empty).any(),'grain conservation')
    return source-exits+enters,sides


def _known(laws):
    # Diagnostic only. A grain departs under the current row's material.
    # Empty sites may receive a grain from the row immediately above.
    return np.stack([np.roll(laws,1,axis=1),laws,np.zeros_like(laws)],axis=2)[:,None]


def _mismatches(forced,options,seen):
    # No field metadata or simulated counterfactuals. Group only observable
    # errors by row and the input site's symbol, including walls.
    wrong = flow._inside(options)!=flow._inside(seen)[:,None]
    symbol = flow._inside(forced)
    result = np.zeros((len(seen),SIDE,3,3),np.int64)
    for k in range(3):
        result[:,2:-2,k,:] = (wrong & (symbol==k)[:,None]).sum(3).transpose(0,2,1)
    return result


def _maps(errors):
    """Three candidates per group, ties go to smallest code."""
    local = errors.argmin(3)
    row = np.broadcast_to(errors.sum(2).argmin(2)[:,:,None],local.shape)
    glob = np.broadcast_to(errors.sum((1,2)).argmin(1)[:,None,None],local.shape)
    shifted = local.copy()
    shifted[:,1:-1] = np.roll(local[:,1:-1],(SIDE-2)//2,axis=1)
    return np.stack([local,glob,row,shifted],axis=1).astype('u1')


def _predict(lut,shifts,frames,drops,cmd,maps,cuda):
    """Same learned context lookup at every site, including all interfaces."""
    forced = flow._force(frames[:,:,None],drops)[:,:,0]
    if cuda:
        import torch
        table = torch.as_tensor(lut,device='cuda')
        values = torch.as_tensor(forced,device='cuda')
        material = torch.gather(torch.as_tensor(maps.copy(),device='cuda'),3,values.long())
        action = torch.as_tensor(cmd,device='cuda')
        keys = torch.zeros_like(values.flatten(2),dtype=torch.int32)
    else:
        values,action,table = forced,cmd,lut
        material = np.take_along_axis(maps,values,axis=3)
        keys = np.zeros((*frames.shape[:2],SIDE**2),'i4')
    flat = values.reshape(*keys.shape)
    for lag in shifts:
        keys *= 3
        if lag=='material':
            keys += material.reshape(*keys.shape)
        elif lag is None:
            keys += action[:,None,None]
        else:
            keys += torch.roll(flat,-lag,2) if cuda else np.roll(flat,-lag,axis=2)
    if cuda:
        return table.index_select(0,keys.flatten().long()).view(*frames.shape).cpu().numpy()
    return table[keys].reshape(frames.shape)


def _counts(old,seen,before,after,laws,mask,sides):
    # Count changes, diagnostic cells, interface diagnostics, incoming crossings
    # and diagonal crossings. Exclude intervention rows at BOTH endpoints.
    lower = (laws!=np.roll(laws,1,axis=1))[:,:,None]
    lower[:,:3] = False
    lower[:,-2:] = False
    vary = mask & lower
    arrivals = lower & (old==0) & (seen==1)
    slides = [s & np.roll(lower,-1,axis=1) for s in sides]
    x,y,p,q = map(flow._inside,(old,seen,before,after))
    active = x!=y
    fields = [a.sum((1,2)) for a in (active,flow._inside(mask),vary,arrivals)]
    fields.append(sum(s.sum((1,2)) for s in slides))
    # Require both the departing and landing cell, before AND after each slide.
    exact = (before==old[:,None]) & (after==seen[:,None])
    crossed = sum((s[:,None] & exact & np.roll(exact,(-1,-d),axis=(2,3))).sum((2,3))
                  for s,d in zip(slides,(-1,1),strict=True))
    for j in range(len(METHODS)):
        right = q[:,j]==y
        fields.extend([(active & right & (p[:,j]==x)).sum((1,2)),
                       (active | (p[:,j]!=q[:,j])).sum((1,2)),
                       (right & flow._inside(mask)).sum((1,2)),
                       (right & flow._inside(vary)).sum((1,2)),crossed[:,j]])
    return np.stack(fields,axis=1)


def _experiment(seed,n,steps,forecast,callback=None):
    laws = _laws(seed,n)
    frame,rain,commands = _public(seed,94001,n,steps)
    truth,preds = sha256(),sha256()
    errors = np.zeros((n,SIDE,3,3),np.int64)
    for drops,cmd in zip(rain,commands,strict=True):
        options = forecast(frame,drops,cmd,None)
        preds.update(options)
        forced = flow._force(frame[:,None,None],drops)[:,0,0]
        seen,_ = _reference(forced,cmd,laws)
        truth.update(seen)
        errors += _mismatches(forced,options,seen)
        frame = seen

    routes = _maps(errors)
    routes.setflags(write=False)
    oracle = _known(laws)
    oracle.setflags(write=False)
    start,rain,commands = _public(seed,94002,n,H)
    def predict(frames,t):
        # The diagnostic is a separate call, isolated from deployable forecasts.
        a = forecast(frames[:,:-1],rain[t],commands[t],routes)
        b = forecast(frames[:,-1:],rain[t],commands[t],oracle)
        result = np.concatenate([a,b],axis=1)
        result.setflags(write=False)
        preds.update(result)
        return result

    def replicate(x):
        return np.broadcast_to(x[:,None],(n,len(METHODS),SIDE,SIDE))
    path = [replicate(start)]
    for t in range(H):
        path.append(predict(path[-1],t))
    # All eight self-fed steps are committed before the first transfer outcome.
    frame = start
    rows = []
    for t in range(H):
        prev = replicate(frame)
        one = predict(prev,t)
        forced = flow._force(prev[:,:1,None],rain[t])[:,0,0]
        seen,sides = _reference(forced,commands[t],laws)
        truth.update(seen)
        variants = np.stack([hidden._step(forced,commands[t],k) for k in range(3)],axis=1)
        mask = variants.min(1)!=variants.max(1)
        rows.append(_counts(frame,seen,prev,one,laws,mask,sides))
        if callback is not None:
            callback(t,*(a.copy() for a in (frame,seen,one,path[t+1],laws,mask)))
        if t==H-1:
            last = _counts(frame,seen,path[t],path[t+1],laws,mask,sides)
        frame = seen
    return dict(errors=b64encode(errors.astype('<u2').tobytes()).decode('ascii'),
                map_sha256=sha256(routes).hexdigest(),forecast_sha256=preds.hexdigest(),
                truth_sha256=truth.hexdigest(),online=np.stack(rows,axis=1).tolist(),
                uncorrected=last.tolist())


def _summary(raw,steps):
    size = steps*flow.INSIDE
    active,sensitive,boundary,crossings,diagonal = raw[:,:5].T
    _check((raw>=0).all() and (raw<=size).all() and (active>0).all() and
           (sensitive>=boundary).all() and (crossings>=diagonal).all() and
           (active>=crossings).all() and (boundary>=diagonal).all(),'exposure')
    result = dict(eligible={},activity=float(active.mean()/size),sensitive_cells=int(sensitive.sum()),
                  interface_cells=int(boundary.sum()),crossings=int(crossings.sum()),
                  diagonal_crossings=int(diagonal.sum()))
    hit,union,good,edge,exact = raw[:,5:].reshape(len(raw),len(METHODS),5).transpose(2,0,1)
    _check((hit<=active[:,None]).all() and (union>=active[:,None]).all() and
           (good>=edge).all() and ((good-edge)<=(sensitive-boundary)[:,None]).all() and
           (exact<=edge).all(),'counts')
    for name,hits,total in [('motion',hit,union),('sensitive',good,sensitive[:,None]),
                            ('interface',edge,boundary[:,None]),('diagonal',exact,diagonal[:,None])]:
        _check((hits<=total).all(),'score bounds')
        # A final transition may have no cross-boundary slide on a board.
        # Count eligible boards explicitly. Never drop boards for a primary gate.
        eligible = (total>0).all(1)
        result['eligible'][name] = int(eligible.sum())
        if eligible.sum()<2:
            result[name] = result['paired_'+name] = None
            continue
        ratios = hits[eligible]/total[eligible]
        result[name] = {k:float(v.mean()) for k,v in zip(METHODS,ratios.T,strict=True)}
        result['paired_'+name] = {k:hidden._paired(ratios[:,0]-v)
                                  for k,v in zip(METHODS[1:],ratios.T[1:],strict=True)}
    return result


def _stats(r,scored):
    n,steps = r['boards'],r['steps']
    laws = _laws(r['seed'],n)
    errors = np.frombuffer(b64decode(r['errors'],validate=True),'<u2').reshape(n,SIDE,3,3)
    _check((errors.sum(2)<=steps*(SIDE-2)).all() and
           not errors[:,[0,1,-2,-1]].any(),'calibration')
    maps = _maps(errors)
    _check(sha256(maps).hexdigest()==r['map_sha256'],'inferred maps')
    identified = (maps[:,0,2:-2,:2]==_known(laws)[:,0,2:-2,:2]).mean((0,1))
    online = np.asarray(r['online'])
    free = np.asarray(r['uncorrected'])
    _check(online.shape==(n,H,WIDTH) and free.shape==(n,WIDTH) and
           online.dtype.kind=='i' and free.dtype.kind=='i' and
           online.min()>=0 and online.max()<=flow.INSIDE and
           np.array_equal(online[:,-1,:5],free[:,:5]),'score arrays')
    a,s,b,c,d = online[:,:,:5].transpose(2,0,1)
    hit,union,good,edge,exact = online[:,:,5:].reshape(n,H,len(METHODS),5).transpose(3,0,1,2)
    _check((s>=b).all() and (a>=c).all() and (c>=d).all() and (b>=d).all()
           and (hit<=a[:,:,None]).all() and (union>=a[:,:,None]).all()
           and (edge<=b[:,:,None]).all() and (good>=edge).all()
           and (good-edge<=(s-b)[:,:,None]).all() and (exact<=edge).all()
           and (exact<=d[:,:,None]).all(),'step counts')
    held = _summary(online.sum(1),H)
    terminal = _summary(free,1)
    decision = None
    if scored:
        def win(row,field,minimum,controls=('global','shifted')):
            return row['eligible'][field]==n and row[field]['local']>=minimum and all(
                row['paired_'+field][k]['supported'] for k in controls)
        decision = dict(sensitive=win(held,'sensitive',.80),
                        boundary=win(held,'interface',.80,('global','row','shifted')),
                        crossing=win(held,'diagonal',.80),motion=win(held,'motion',.90),
                        rollout=win(terminal,'motion',.80),
                        exposure=held['activity']>=.05 and held['diagonal_crossings']>=50*n)
        decision['passed'] = all(decision.values())
    return dict(empty_map=float(identified[0]),grain_map=float(identified[1]),
                transfer=held,open_eight=terminal,decision=decision)


def _schedule(seed,n,steps):
    h = sha256()
    h.update(_laws(seed,n))
    for tag,duration in ((94001,steps),(94002,H)):
        for a in _public(seed,tag,n,duration):
            h.update(a)
    return h.hexdigest()


def _evidence(r):
    return shared_run.digest({k:r[k] for k in ('schedule_sha256','rule_sha256','errors',
        'map_sha256','forecast_sha256','truth_sha256','online','uncorrected')})


def run(stage,seed,ex,callback=None):
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    model,offsets,_ = hidden._fit(ex,fit_seed,train)
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and
               ex.records['conditional']['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    lut = flow.compile_rule(model)
    shifts = flow._shifts(offsets)
    times = {k:{d:0 for d in ex.backend.devices} for k in ('calibrate','transfer','known')}
    cells = [0,0]

    def forecast(x,rain,cmd,maps):
        t = times['calibrate' if maps is None else 'known' if x.shape[1]==1 else 'transfer']
        for device in ex.backend.devices:
            if maps is None:
                f = switch._cpu if device=='cpu' else switch._cuda
                forecast,ns = shared_run.timed(device,f,lut,shifts,x,rain[None],cmd[None])
                value = forecast[0]
            else:
                value,ns = shared_run.timed(device,_predict,lut,shifts,x,rain,cmd,maps,device=='cuda')
            t[device] += ns
            if device=='cpu':
                reference = value
            else:
                _check(np.array_equal(reference,value),'CPU/CUDA predictions')
        cells[int(maps is not None)] += reference.size
        reference.setflags(write=False)
        return reference

    data = _experiment(seed,n,steps,forecast,callback)
    r = dict(train=train*6*hidden.CELLS,test=cells[1],calibration_cells=cells[0],seed=seed,
             boards=n,steps=steps,side=SIDE,fit_seed=fit_seed,offsets=offsets,timings_ns=times,
             rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,
             schedule_sha256=_schedule(seed,n,steps),map_bytes_per_world=SIDE*3,**data)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,r,models,selection):
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['calibration_cells']==3*n*steps*SIDE**2 and r['test']==2*n*H*len(METHODS)*SIDE**2
           and r['rule_bytes']==flow.KEYS and r['map_bytes_per_world']==SIDE*3,'dimensions')
    offsets = r['offsets']
    _check(len(set(offsets))==len(offsets)==10 and 0<=min(offsets)<=max(offsets)<=256
           and selection==[dict(seed=fit_seed,rows=8192,candidates=257,selected=offsets)],'selection')
    _check(set(models)=={'conditional'},'model names')
    model = models['conditional']
    _check(model['train']==r['train'] and model['score_rows']==flow.KEYS and
           model['vote_entries']==3*flow.KEYS and model['input_width']==11 and
           model['target_bytes']==[0,1,2] and model['model']['tables']==11 and
           set(r['timings_ns'])=={'calibrate','transfer','known'} and
           all(t.keys()==model['predict_ns'].keys() and min(t.values())>0
               for t in r['timings_ns'].values()),'compilation')
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and model['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    for k in ('truth','rule','forecast','map','schedule'):
        _check(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']),'digest')
    _check(_schedule(seed,n,steps)==r['schedule_sha256'] and
           r['evidence_sha256']==_evidence(r),'evidence')

    def match(a,b):
        if isinstance(b,dict):
            _check(a.keys()==b.keys(),'statistic keys')
            for k,v in b.items():
                match(a[k],v)
        elif isinstance(b,float):
            _check(isclose(a,b,abs_tol=1e-12,rel_tol=0),'statistic')
        else:
            _check(a==b and type(a)==type(b),'count or decision')
    for k,v in _stats(r,stage=='full').items():
        match(r[k],v)
