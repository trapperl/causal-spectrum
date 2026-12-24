"""090. Estimate switch probability from elapsed time on separate observed boards."""
from base64 import b64encode, b64decode
from hashlib import sha256
from math import isclose
import re

import numpy as np

import adapt_futures as paths
import expand_switch as switch
import frontier_flow as flow
import next_hidden as hidden
import shared_run


# Pretraining, timing boards, test boards, transitions after calibration.
SIZES = dict(smoke=(16,12,6,64),pilot=(32,16,8,80),full=(128,64,24,128))
SIDE, H, BIN = flow.SIDE, paths.H, 4
METHODS = ('elapsed','cumulative','pooled','fixed','single')
WIDTH = 1+2*len(METHODS)


def _check(ok,field):
    if not ok:
        raise ValueError('Invalid timing study '+field)


def _training_seed(seed):
    return int(np.random.SeedSequence([seed,90001]).generate_state(1)[0])


def _history(memory):
    """Block-start age in steps and block outcomes from inferred laws alone."""
    steps,n = len(memory)-1,memory.shape[1]
    changed = memory[1:]!=memory[:-1]
    now = np.arange(1,steps+1)[:,None]
    last = np.maximum.accumulate(np.where(changed,now,0),axis=0)
    age = np.vstack([np.zeros(n,int),now-last])
    return age[:-1:H],changed.reshape(-1,H,n).any(1)


def _clock(memory,cuda=False):
    """Count quiet and disrupted blocks by age, then pool for the blind control."""
    age,change = _history(memory)
    address = ((age//BIN)*2+change).ravel()
    span = 2*((len(memory)-1)//BIN)
    if cuda:
        import torch
        hits = torch.bincount(torch.as_tensor(address,device='cuda'),minlength=span).cpu().numpy()
    else:
        hits = np.bincount(address,minlength=span)
    counts = hits.reshape(-1,2)
    return np.vstack([counts,counts.sum(0)]).astype('<i4')


def _weights(clock,age,b,previous):
    # A numerator per path. The change numerator is repeated on each of 16 paths.
    def smooth(counts):
        quiet,changes = counts.T
        return np.stack([2*H*(4+quiet),1+changes],axis=1)
    return np.stack([smooth(clock[age//BIN]), paths._weights(b,previous),
                     smooth(np.broadcast_to(clock[-1],(len(age),2))),
                     np.tile([2*H*4,1],(len(age),1)),np.tile([1,0],(len(age),1))],
                    axis=1).astype('i4')


def _branch(lut,shifts,x,rain,cmd,codes,w,cuda):
    # Keep the 088 kernel and controls intact. A stay vote plus the unweighted
    # count among the 16 alternatives suffices for any block switch probability.
    states,old = paths._branch(lut,shifts,x,rain,cmd,codes,w[:,1].copy(),cuda)
    if cuda:
        import torch
        old = torch.as_tensor(old,device='cuda')
        w = torch.as_tensor(w,device='cuda')
    base = old[:,1:2]
    switched = old[:,2:3]-base
    votes = base*w[:,:,0,None,None,None] + switched*w[:,:,1,None,None,None]
    if cuda:
        votes,old = votes.cpu().numpy(),old.cpu().numpy()
    _check(np.array_equal(votes[:,[1,3,4]],old[:,[0,3,1]]),'088 controls')
    return states,votes


def _den(w):
    return w[...,0].astype('i8')+2*H*w[...,1]


def _counts(votes,weights,truth,mask):
    """Save exact numerators. Every method can have a different denominator."""
    votes,truth,mask = map(flow._inside,(votes,truth,mask))
    rows = [[np.full(len(truth),flow.INSIDE),mask.sum((1,2))]]
    observed = np.arange(3)[None,:,None,None]==truth[:,None]
    for j,d in enumerate(_den(weights).T):
        v = votes[:,j]
        error = ((v-observed*d[:,None,None,None])**2).sum(1)
        for field in (v.argmax(1)==truth,error):
            rows.append([field.sum((1,2)),(field*mask).sum((1,2))])
    return np.stack(rows,axis=-1).transpose(1,0,2)


def _schedule(seed,n,steps):
    x,rain,cmd = switch._public(seed,n,steps)
    initial,both = switch._laws(seed,n,steps)
    labels = np.vstack([initial,both[:,:n]])
    digest = sha256()
    for value in (x,rain,cmd,labels):
        digest.update(value)
    return x,rain,cmd,labels,digest.hexdigest()


def _world(seed,n,steps,forecast,clock=None):
    """A training world produces only observed errors. Test uses a frozen clock."""
    start,rain,cmd,labels,schedule = _schedule(seed,n,steps)
    predictions,truth = sha256(),sha256()
    errors,blocks,issued = [],[],[]

    def observe(frame,j):
        options = forecast(frame,rain[j:j+1],cmd[j:j+1])
        predictions.update(options)
        seen,mask = switch._reference(frame,rain[j],cmd[j],labels[j])
        truth.update(seen)
        inferred,err = switch._observe(options[0],seen)
        errors.append(err)
        return seen,mask,inferred

    frame,_,memory = observe(start,0)
    age,previous = np.zeros((2,n),dtype='i4')
    for b in range(steps//H):
        begin = 1+b*H
        if clock is not None:
            w = _weights(clock,age,b,previous)
            issued.append(w)
            frames,votes = forecast(frame,rain[begin:begin+H],cmd[begin:begin+H],
                                    paths._paths(memory),w)
            _check((votes>=0).all() and
                   (votes.sum(2)==_den(w)[:,:,None,None]).all(),'vote mass')
            votes.setflags(write=False)
            predictions.update(frames)
            predictions.update(votes.astype('<i4',copy=False))
            del frames
        changed = np.zeros(n,bool)
        for j in range(begin,begin+H):
            frame,mask,new = observe(frame,j)
            changed |= new!=memory
            age = np.where(new!=memory,0,age+1)
            memory = new
        previous += changed
        if clock is not None:
            blocks.append(_counts(votes,w,frame,mask))
    log = np.stack(errors).astype('<u2')
    r = dict(schedule_sha256=schedule,forecast_sha256=predictions.hexdigest(),
             truth_sha256=truth.hexdigest(),errors=b64encode(log.tobytes()).decode('ascii'))
    if clock is not None:
        r.update(blocks=np.stack(blocks,axis=1).tolist(),
                 weights_sha256=sha256(np.stack(issued).astype('<i4')).hexdigest())
    return r,log.argmin(2)


def _compare(score,loss):
    values = {k:float(v.mean()) for k,v in zip(METHODS,score.T,strict=True)}
    delta = (score[:,1:]-score[:,:1])*(1 if loss else -1)
    paired = {k:hidden._paired(v) for k,v in zip(METHODS[1:],delta.T,strict=True)}
    return values,paired


def _summarize(raw,den,keep):
    num = (raw[...,0]*keep).sum(1)
    _check((num>0).all(),'support per board')
    result = dict(blocks=int(keep.sum()),cells=int(num.sum()))
    for name,field in [('accuracy',raw[...,1::2]),('brier',raw[...,2::2]/(2*den**2))]:
        ratios = (field*keep[...,None]).sum(1)/num[:,None]
        result[name],result['paired_'+name] = _compare(ratios,name=='brier')
    return result


def _decode(world,n,steps):
    errors = np.frombuffer(b64decode(world['errors'],validate=True),'<u2').reshape(steps+1,n,3)
    _check(errors.max()<=flow.INSIDE,'errors')
    return errors.argmin(2)


def _stats(r,scored):
    n,steps,m = r['boards'],r['steps'],r['timing_boards']
    clock = _clock(_decode(r['timing'],m,steps))
    _check(clock.tolist()==r['clock'] and clock.nbytes==r['clock_bytes'],'learned counts')
    test = r['evaluation']
    memory = _decode(test,n,steps)
    age,empirical = _history(memory)
    prior = empirical.cumsum(0)-empirical
    weights = np.stack([_weights(clock,a,b,prior[b]) for b,a in enumerate(age)])
    _check(sha256(weights.astype('<i4')).hexdigest()==test['weights_sha256'],'risk replay')
    den = _den(weights).transpose(1,0,2)
    risk = 2*H*weights[:,:,:,1].transpose(1,0,2)/den
    initial,both = switch._laws(r['seed'],n,steps)
    labels = np.vstack([initial,both[:,:n]])
    changes = (labels[1:]!=labels[:-1]).reshape(-1,H,n).sum(1).T
    _check(changes.max()<=1 and (changes.sum(1)==3).all(),'schedule')
    after = np.column_stack([np.zeros(n,bool),empirical[:-1].T])
    event,paired = _compare(((risk-changes[:,:,None])**2).mean(1),True)
    timing = dict(brier=event,paired_brier=paired,true_changes=int(changes.sum()),
                  detected=int((empirical.T & (changes==1)).sum()),
                  false_alarms=int((empirical.T & (changes==0)).sum()),
                  correct_law=float((memory==labels).mean()))
    for name,mask in [('disrupted',changes==1),('quiet',changes==0),('after_change',after)]:
        timing[name] = dict(blocks=int(mask.sum()),changes=int(changes[mask].sum()),
                            risk={k:float(a[mask].mean()) if mask.any() else None
                                  for k,a in zip(METHODS,risk.transpose(2,0,1),strict=True)})
    rows = np.asarray(test['blocks'])
    _check(rows.shape==(n,steps//H,2,WIDTH) and rows.dtype.kind=='i' and
           rows.min()>=0 and rows.max()<=2*flow.INSIDE*den.max()**2 and
           (rows[:,:,0,0]==flow.INSIDE).all(),'counts')
    for part in (rows[:,:,1],rows[:,:,0]-rows[:,:,1]):
        num,hits,err = part[...,0:1],part[...,1::2],part[...,2::2]
        _check((part>=0).all() and (hits<=num).all() and (err<=2*den**2*num).all() and
               (err%2==0).all() and (2*err>=(num-hits)*den**2).all() and
               (err[:,:,-1:]==2*(num-hits[:,:,-1:])).all(),'Brier bounds')
    summaries = {}
    for name,keep in [('overall',changes>=0),('disrupted',changes==1),('uninterrupted',changes==0)]:
        summaries[name] = {k:_summarize(rows[:,:,i],den,keep)
                           for i,k in enumerate(('interior','sensitive'))}
    decision = None
    if scored:
        gain = summaries['overall']['sensitive']['paired_brier']
        quiet = summaries['uninterrupted']['sensitive']['paired_accuracy']['single']
        controls = ('cumulative','pooled')
        decision = dict(event=all(paired[k]['supported'] for k in controls),
                        timing=all(gain[k]['supported'] for k in controls),
                        single=gain['single']['supported'],stable=quiet['gain']-2*quiet['se']>-.01)
        decision['passed'] = all(decision.values())
        decision['beats_fixed'] = gain['fixed']['supported']
    return dict(switch_risk=timing,decision=decision,**summaries)


def _evidence(r):
    return shared_run.digest({k:r[k] for k in ('timing','evaluation','rule_sha256','clock')})


def run(stage,seed,ex):
    train,m,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    model,offsets,_ = hidden._fit(ex,fit_seed,train)
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and
               ex.records['conditional']['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    lut = flow.compile_rule(model)
    shifts = flow._shifts(offsets)
    times = {kind:{k:0 for k in ex.backend.devices} for kind in ('observing','branching','clock')}
    cells = 0

    def forecast(x,rain,cmd,*branch):
        nonlocal cells
        args = (lut,shifts,x,rain,cmd)
        values = {}
        cost = times['branching' if branch else 'observing']
        for device in cost:
            if branch:
                value,ns = shared_run.timed(device,_branch,*args,*branch,device=='cuda')
            else:
                f = switch._cpu if device=='cpu' else switch._cuda
                path,ns = shared_run.timed(device,f,*args)
                value = (path,)
            values[device] = value
            cost[device] += ns
        cpu = values['cpu']
        if 'cuda' in cost:
            _check(all(np.array_equal(a,b) for a,b in zip(cpu,values['cuda'],strict=True)),
                   'all forecast cells and integer masses')
        cells += cpu[0].size
        return cpu if branch else cpu[0]

    timing_seed = _training_seed(seed)
    _check(timing_seed!=seed,'independent seeds')
    timing,ids = _world(timing_seed,m,steps,forecast)
    clock = None
    for device in times['clock']:
        table,ns = shared_run.timed(device,_clock,ids,device=='cuda')
        times['clock'][device] = ns
        _check(clock is None or np.array_equal(table,clock),'clock counts')
        clock = table
    clock.setflags(write=False)
    before = cells
    evaluation,_ = _world(seed,n,steps,forecast,clock)
    r = dict(train=train*6*hidden.CELLS,test=cells-before,timing_cells=before,
             endpoint_masses=n*(steps//H)*SIDE**2*3*len(METHODS),seed=seed,boards=n,
             timing_seed=timing_seed,timing_boards=m,steps=steps,side=SIDE,
             fit_seed=fit_seed,offsets=offsets,timings_ns=times,
             rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,
             clock=clock.tolist(),clock_bytes=clock.nbytes,timing=timing,evaluation=evaluation)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,r,models,selection):
    """Rebuild both schedules, timing counts, issued estimates and paired effects."""
    train,m,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['test']==n*SIDE**2*(3+(3+paths.PATHS)*steps) and
           r['endpoint_masses']==n*(steps//H)*SIDE**2*3*len(METHODS) and
           r['timing_cells']==m*SIDE**2*3*(steps+1) and r['rule_bytes']==flow.KEYS and
           r['timing_seed']==_training_seed(seed)!=seed and r['timing_boards']==m,'dimensions')
    offsets = r['offsets']
    _check(len(set(offsets))==len(offsets)==10 and 0<=min(offsets)<=max(offsets)<=256
           and selection==[dict(seed=fit_seed,rows=8192,candidates=257,selected=offsets)],'selection')
    _check(set(models)=={'conditional'},'model names')
    model = models['conditional']
    _check(model['train']==r['train'] and model['score_rows']==flow.KEYS and
           model['vote_entries']==3*flow.KEYS and model['input_width']==11 and
           model['target_bytes']==[0,1,2] and model['model']['tables']==11 and
           set(r['timings_ns'])=={'observing','branching','clock'} and
           all(t.keys()==model['predict_ns'].keys() and min(t.values())>0
               for t in r['timings_ns'].values()),'compilation')
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and model['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    _check(_evidence(r)==r['evidence_sha256'] and re.fullmatch('[a-f0-9]{64}',r['rule_sha256']),
           'evidence')
    for key,s,count in [('timing',r['timing_seed'],m),('evaluation',seed,n)]:
        _check(r[key]['schedule_sha256']==_schedule(s,count,steps)[-1],'schedule')
        for field in ('truth_sha256','forecast_sha256'):
            _check(re.fullmatch('[a-f0-9]{64}',r[key][field]),'digest')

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
