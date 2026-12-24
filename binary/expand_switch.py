"""086. Adapt a frozen predictor to unannounced changes in flowing sand."""
from base64 import b64decode, b64encode
from hashlib import sha256
from math import isclose
import re

import numpy as np

import frontier_flow as flow
import next_hidden as hidden
import shared_run


# Training boards, paired test boards, scored steps after calibration.
SIZES = dict(smoke=(16,6,32), pilot=(32,8,48), full=(128,24,128))
SIDE, HORIZON = flow.SIDE, 8
METHODS = ('adaptive','frozen','blind','known')
CONTROLS = ('frozen','blind')
AGES = ('initial','surprise','next','two_three','later','static')
# active, law-sensitive, then exact transition hits, union and law-sensitive hits per method
WIDTH = 2+3*len(METHODS)


def _check(ok, field):
    if not ok:
        raise ValueError('Invalid switch study '+field)


def _public(seed,n,steps):
    # One extra transition for calibration. The twins receive identical interventions.
    start,rain,_ = flow.inputs(seed,n,steps+1)
    actions = np.random.default_rng([seed,86001]).integers(2,size=(steps+1,n),dtype=np.uint8)
    return start,rain,actions


def _laws(seed,n,steps):
    """Scorer only. Uniform triples subject to a minimum dwell time in all four runs."""
    rng = np.random.default_rng([seed,86002])
    gap = steps//8
    switches = np.stack([np.sort(rng.choice(steps-4*gap+3,3,replace=False))
                         for _ in range(n)])+gap+np.arange(3)*(gap-1)
    initial = rng.integers(3,size=n,dtype=np.uint8)
    jumps = rng.integers(1,3,size=(n,3),dtype=np.uint8)
    schedule = np.zeros((steps,n),np.uint8)
    schedule[switches,np.arange(n)[:,None]] = jumps
    changing = ((schedule.cumsum(0)+initial)%3).astype(np.uint8)
    static = np.broadcast_to(initial,changing.shape)
    return initial,np.concatenate((changing,static),axis=1)


def _cpu(lut,shifts,x,rain,cmd):
    """Three independent material hypotheses per world. No access to the schedule."""
    frame = np.broadcast_to(x[:,None],(len(x),3,SIDE,SIDE))
    law = np.arange(3,dtype=np.uint8)[None,:,None]
    out = np.empty((len(cmd),*frame.shape),np.uint8)
    for j,action in enumerate(cmd):
        forced = flow._force(frame[:,:,None],rain[j])[:,:,0]
        flat = forced.reshape(len(x),3,-1)
        key = np.zeros(flat.shape,np.int32)
        for lag in shifts:
            key *= 3
            if lag=='material':
                key += law
            elif lag is None:
                key += action[:,None,None]
            else:
                key += np.roll(flat,-lag,axis=-1)
        out[j] = lut[key].reshape(frame.shape)
        frame = out[j]
    return out


def _cuda(lut,shifts,x,rain,cmd):
    import torch
    table = torch.as_tensor(lut,device='cuda')
    frame = torch.as_tensor(x,device='cuda')[:,None].expand(-1,3,-1,-1)
    drops = torch.as_tensor(rain,device='cuda')
    law = torch.arange(3,dtype=torch.int32,device='cuda')[None,:,None]
    out = torch.empty((len(cmd),*frame.shape),dtype=torch.uint8,device='cuda')
    for j,action in enumerate(torch.as_tensor(cmd,device='cuda')):
        forced = frame.contiguous().clone()
        forced[...,1,1:-1].masked_fill_(drops[j,:,None,:],1)
        forced[...,-2,1:-1] = 0
        flat = forced.flatten(-2)
        key = torch.zeros_like(flat,dtype=torch.int32)
        for lag in shifts:
            key.mul_(3)
            if lag=='material':
                key.add_(law)
            elif lag is None:
                key.add_(action[:,None,None])
            else:
                key.add_(torch.roll(flat,-lag,-1))
        frame = table.index_select(0,key.flatten().long()).reshape_as(frame)
        out[j].copy_(frame)
    return out.cpu().numpy()


def _commit(candidates,memory,frozen):
    """Commit the three deployable forecasts before the next observation."""
    i = np.arange(len(memory))
    a,b,c = candidates[:,0],candidates[:,1],candidates[:,2]
    majority = np.where((a==b)|(a==c),a,np.where(b==c,b,0))
    choice = np.stack([candidates[i,memory],candidates[i,frozen],majority],axis=1)
    choice.setflags(write=False)
    return choice


def _reference(frame,drops,cmd,laws):
    """Only the scorer can advance the world. All three outcomes allow a sensitive mask."""
    source = flow._force(frame[:,None,None],drops)[:,0,0]
    options = np.stack([hidden._step(source,cmd,k) for k in range(3)],axis=1)
    return options[np.arange(len(frame)),laws],options.min(1)!=options.max(1)


def _observe(candidates,seen):
    # Training material codes are not supplied here. Ties favor the lowest code.
    errors = (flow._inside(candidates)!=flow._inside(seen)[:,None]).sum((2,3))
    return errors.argmin(1).astype(np.uint8),errors


def _counts(old,new,mask,before,after):
    """Counterfactual mask is scored only. Exclude rim and both outside intervention rows."""
    x,y,v,b,a = [flow._inside(z) for z in (old,new,mask,before,after)]
    active = x!=y
    good = a==y[:,None]
    fields = [active,v]
    for k in range(len(METHODS)):
        fields.extend([active & good[:,k] & (b[:,k]==x),
                       active | (a[:,k]!=b[:,k]), v & good[:,k]])
    return np.stack([m.sum((1,2)) for m in fields],axis=1)


def _ages(initial,laws):
    n = len(initial)
    change = laws[:,:n]!=np.vstack([initial,laws[:-1,:n]])
    last = np.maximum.accumulate(np.where(change,np.arange(len(laws))[:,None],-1),axis=0)
    age = np.arange(len(laws))[:,None]-last
    bucket = np.where(last<0,0,np.select([age==0,age==1,age<4],[1,2,3],default=4))
    return change,np.concatenate([bucket,np.full_like(bucket,5)],axis=1)


def _with_known(choices,options,law):
    # Diagnostic oracle at forecast issue time. It cannot see later law changes.
    return np.concatenate((choices,options[np.arange(len(law)),law][:,None]),axis=1)


def _experiment(seed,n,steps,forecast):
    start,rain,actions = _public(seed,n,steps)
    initial,laws = _laws(seed,n,steps)
    change,age = _ages(initial,laws)
    predictions,truth = sha256(),sha256()
    errors = []
    online = np.zeros((n,len(AGES),WIDTH),np.int64)
    free = np.zeros((n,2,WIDTH),np.int64)
    last = np.zeros(n,np.int64)
    # Per event, at surprise and the very next step, save sensitive cells and adaptive hits.
    by_event = np.zeros((n,3,2,2),np.int64)
    event_index = change.cumsum(0)-1
    # Observe the first transition before splitting into changing and unchanged twins.
    options = forecast(start,rain[:1],actions[:1])[0]
    predictions.update(options)
    seen,_ = _reference(start,rain[0],actions[0],initial)
    truth.update(seen)
    calibrated,err = _observe(options,seen)
    errors.append(err)
    frozen = np.tile(calibrated,2)
    frozen.setflags(write=False)
    memory = frozen
    frame = np.concatenate((seen,seen))
    for t in range(steps):
        j = t+1
        if t%HORIZON==0:
            # Open-loop forecasts are frozen for a whole block. Score only step 8.
            path = forecast(frame[:n],rain[j:j+HORIZON],actions[j:j+HORIZON])
            locked = [_commit(a,memory[:n],frozen[:n]) for a in path[-2:]]
            predictions.update(path)
            for y in locked:
                predictions.update(y)
        drops,cmd = np.tile(rain[j],(2,1)),np.tile(actions[j],2)
        options = forecast(frame,drops[None],cmd[None])[0]
        choices = _commit(options,memory,frozen)
        predictions.update(options)
        predictions.update(choices)
        seen,vary = _reference(frame,drops,cmd,laws[t])
        truth.update(seen)
        memory,err = _observe(options,seen)
        errors.append(err)
        preds = _with_known(choices,options,laws[t])
        rows = _counts(frame,seen,vary,np.broadcast_to(frame[:,None],preds.shape),preds)
        # All methods share the observed starting frame in one-step mode.
        online[np.arange(n),age[t,:n]] += rows[:n]
        online[:,5] += rows[n:]
        for j_age in (0,1):
            i = np.flatnonzero(age[t,:n]==1+j_age)
            by_event[i,event_index[t,i],j_age] = rows[i][:,[1,4]]
        if t>=3*steps//4:
            last += rows[:n,0]
        if j%HORIZON==0:
            begin = j-HORIZON
            disrupted = change[begin:j].any(0).astype(int)
            before,after = [_with_known(a,b,laws[begin,:n]) for a,b in zip(locked,path[-2:])]
            free[np.arange(n),disrupted] += _counts(frame[:n],seen[:n],vary[:n],before,after)
        frame = seen
    log = np.concatenate(errors).astype('<u2')
    return dict(start_sha256=sha256(start).hexdigest(),rain_sha256=sha256(rain).hexdigest(),
                action_sha256=sha256(actions).hexdigest(),law_sha256=sha256(laws).hexdigest(),
                forecast_sha256=predictions.hexdigest(),truth_sha256=truth.hexdigest(),
                errors=b64encode(log.tobytes()).decode('ascii'), online=online.tolist(),
                blocks=free.tolist(),late_active=last.tolist(),by_event=by_event.tolist())


def _memory(log,initial,laws,change,by_event):
    n,steps = len(initial),len(laws)
    records = np.frombuffer(b64decode(log,validate=True),dtype='<u2').reshape((1+2*steps)*n,3)
    _check(records.max()<=flow.INSIDE,'error bounds')
    ids = records.argmin(1)
    calibrated = ids[:n]
    after = ids[n:].reshape(steps,2*n)
    before = np.vstack([np.tile(calibrated,2),after[:-1]])
    # Any error in calibration is carried into both branches.
    events = []
    for i in range(n):
        times = np.flatnonzero(change[:,i])
        for a,b in zip(times,[*times[1:],steps]):
            good = np.flatnonzero(after[a:b,i]==laws[a,i])
            events.append(int(good[0]+1) if len(good) else None)
    # Directional counts are descriptive only. No event is an independent board.
    counts = {}
    board,event = np.nonzero(change.T)
    for a,src in enumerate(hidden.LAWS):
        for b,dst in enumerate(hidden.LAWS):
            if a==b:
                continue
            keep = (laws[event-1,board]==a)&(laws[event,board]==b)
            t,i = event[keep],board[keep]
            raw = by_event.reshape(-1,2,2)[keep].sum(0)
            counts[src+'_to_'+dst] = dict(events=len(i),boards=len(np.unique(i)),
                before_correct=int((before[t,i]==b).sum()),after_one_correct=int((after[t,i]==b).sum()),
                sensitive=[float(h/d) if d else None for d,h in raw])
    alarm = after!=before
    same = ~change
    return dict(calibration=float((calibrated==initial).mean()),events=len(events),
                by_direction=counts,lag_observations=events,unrecovered=events.count(None),
                at_switch=float((before[:,:n][change]==laws[:,:n][change]).mean()),
                after_one=events.count(1)/len(events),
                after_two=sum(d in (1,2) for d in events)/len(events),
                static_false_rate=float(alarm[:,n:].mean()),
                stable_false_rate=float(alarm[:,:n][same].mean()),
                online_accuracy=float((before[:,:n]==laws[:,:n]).mean()),
                static_accuracy=float((before[:,n:]==laws[:,n:]).mean()))


def _summarize(data,exposures,paired=False):
    # Average ratios over the independent boards, never across individual cells.
    _check(np.all(data[:,:2]<=exposures[:,None]*flow.INSIDE),'exposure bounds')
    active,vary = data[:,:2].T
    out = dict(steps=int(exposures.sum()),active=float(active.sum()/max(1,exposures.sum()*flow.INSIDE)))
    for field in ('movement','sensitive'):
        scores = {}
        for j,name in enumerate(METHODS):
            hit,union,correct = data[:,2+3*j:5+3*j].T
            _check((hit<=active).all() and (union>=active).all() and
                   (union<=exposures*flow.INSIDE).all() and (correct<=vary).all(),'scores')
            a,b = (hit,union) if field=='movement' else (correct,vary)
            if paired:
                _check((b>0).all(),'paired support')
            scores[name] = a[b>0]/b[b>0]
        out[field] = {k:float(v.mean()) if len(v) else None for k,v in scores.items()}
        if paired:
            out['paired_'+field] = {k:hidden._paired(scores['adaptive']-scores[k]) for k in CONTROLS}
    return out


def _stats(r,scored):
    seed,n,steps = r['seed'],r['boards'],r['steps']
    initial,laws = _laws(seed,n,steps)
    change,age = _ages(initial,laws)
    by_event = np.asarray(r['by_event'])
    rows,blocks,late = map(np.array,[r['online'],r['blocks'],r['late_active']])
    for a,s in [(rows,(n,len(AGES),WIDTH)),(blocks,(n,2,WIDTH)),(late,(n,))]:
        _check(a.shape==s and a.dtype.kind in 'iu' and a.min()>=0 and
               a.max()<=steps*flow.INSIDE,'counts')
    _check(by_event.shape==(n,3,2,2) and by_event.dtype.kind in 'iu' and
           by_event.min()>=0 and by_event.max()<=flow.INSIDE and
           (by_event[...,1]<=by_event[...,0]).all() and
           np.array_equal(by_event.sum(1),rows[:,1:3][:,:,[1,4]]),'directional counts')
    memory = _memory(r['errors'],initial,laws,change,by_event)
    exposure = np.stack([(age==j).reshape(steps,2,n).sum((0,1))
                         for j in range(len(AGES))],axis=1)
    phases = {name:_summarize(rows[:,j],exposure[:,j]) for j,name in enumerate(AGES)}
    overall = _summarize(rows[:,:5].sum(1),exposure[:,:5].sum(1),True)
    recovered = _summarize(rows[:,2:5].sum(1),exposure[:,2:5].sum(1),True)
    cross = change.reshape(-1,HORIZON,n).any(1).sum(0)
    total = np.full(n,steps//HORIZON)
    free = _summarize(blocks.sum(1),total,True)
    quiet = _summarize(blocks[:,0],total-cross)
    disrupted = _summarize(blocks[:,1],cross)
    _check((late<=steps//4*flow.INSIDE).all() and
           (late<=rows[:,:5,0].sum(1)).all(),'late motion')
    active = float(late.mean()/(steps//4*flow.INSIDE))
    decision = None
    if scored:
        def passes(row,key,target):
            return row[key]['adaptive']>=target and all(
                row['paired_'+key][k]['supported'] for k in CONTROLS)
        decision = dict(detection=memory['after_one']>=.90, stable=memory['static_false_rate']<=.01,
                        activity=active>=.05, recovered=passes(recovered,'sensitive',.90),
                        online=passes(overall,'movement',.90), free=passes(free,'movement',.80))
        decision['passed'] = all(decision.values())
    return dict(memory=memory,phases=phases,online_all=overall,recovered=recovered,
                open_eight=free,uninterrupted=quiet,disrupted=disrupted,
                last_quarter_activity=active,decision=decision)


def _evidence(r):
    return shared_run.digest({k:r[k] for k in ('start_sha256','rain_sha256','action_sha256',
        'law_sha256','forecast_sha256','truth_sha256','rule_sha256','errors','online',
        'blocks','late_active','by_event')})


def run(stage,seed,ex):
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    model,offsets,_ = hidden._fit(ex,fit_seed,train)
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and
               ex.records['conditional']['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    lut = flow.compile_rule(model)
    shifts = flow._shifts(offsets)
    times = {k:0 for k in ex.backend.devices}
    cells = 0

    def forecast(x,rain,cmd):
        nonlocal cells
        path,ns = shared_run.timed('cpu',_cpu,lut,shifts,x,rain,cmd)
        times['cpu'] += ns
        if 'cuda' in times:
            gpu,ns = shared_run.timed('cuda',_cuda,lut,shifts,x,rain,cmd)
            times['cuda'] += ns
            _check(np.array_equal(path,gpu),'all forecast cells')
        cells += path.size
        path.setflags(write=False)
        return path
    data = _experiment(seed,n,steps,forecast)
    r = dict(train=train*6*hidden.CELLS,test=cells,seed=seed,boards=n,steps=steps,
             side=SIDE,fit_seed=fit_seed,offsets=offsets,rollout_ns=times,
             rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,**data)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,result,models,selection):
    """Rebuild phase and switch counts, lag histogram, paired gains and gate decisions."""
    r = result
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['test']==3*n*SIDE**2*(1+3*steps) and r['rule_bytes']==flow.KEYS,'dimensions')
    offsets = r['offsets']
    _check(len(set(offsets))==len(offsets)==10 and 0<=min(offsets)<=max(offsets)<=256
           and selection==[dict(seed=fit_seed,rows=8192,candidates=257,selected=offsets)],'selection')
    _check(set(models)=={'conditional'},'model names')
    model = models['conditional']
    _check(model['train']==r['train'] and model['score_rows']==flow.KEYS and
           model['vote_entries']==3*flow.KEYS and model['input_width']==11 and
           model['target_bytes']==[0,1,2] and model['model']['tables']==11 and
           r['rollout_ns'].keys()==model['predict_ns'].keys() and
           min(r['rollout_ns'].values())>0,'compilation')
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and model['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    for k in ('start','rain','action','law','forecast','truth','rule'):
        _check(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']),'digest')
    _check(_evidence(r)==r['evidence_sha256'],'evidence')
    start,rain,cmd = _public(seed,n,steps)
    for key,a in zip(('start','rain','action','law'),(start,rain,cmd,_laws(seed,n,steps)[1])):
        _check(sha256(a).hexdigest()==r[key+'_sha256'],'schedule')

    def match(a,b):
        if isinstance(b,dict):
            _check(a.keys()==b.keys(),'statistic keys')
            for k,v in b.items():
                match(a[k],v)
        elif isinstance(b,float):
            _check(isclose(a,b,abs_tol=1e-12,rel_tol=0),'statistic')
        else:
            _check(a==b,'count or decision')
    for k,v in _stats(r,stage=='full').items():
        match(r[k],v)
