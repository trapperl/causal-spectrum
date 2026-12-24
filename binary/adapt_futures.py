"""088. Score probabilities from competing eight-step sand futures."""
from base64 import b64decode, b64encode
from hashlib import sha256
from math import isclose
import re

import numpy as np

import expand_switch as switch
import frontier_flow as flow
import next_hidden as hidden
import shared_run


# Keeping at least 64 steps ensures a minimum dwell of eight in every profile.
SIZES = dict(smoke=(16,6,64), pilot=(32,8,80), full=(128,24,128))
SIDE, H = flow.SIDE, switch.HORIZON
PATHS = 1+2*H
METHODS = ('weighted','single','uniform','fixed','constant_three','blind')
WIDTH = 1+2*len(METHODS)


def _check(ok, field):
    if not ok:
        raise ValueError('Invalid futures '+field)


def _paths(memory):
    """Order: persist, then the two other codes from each possible switch step."""
    steps = np.arange(H)[:,None]
    jumps = (steps >= np.arange(H)[None,:])[:,:,None] * np.array([1,2])
    delta = np.column_stack([np.zeros(H,int),jumps.reshape(H,-1)])
    return ((memory[None,:,None]+delta[:,None,:])%3).astype('u1')


def _weights(block, observed):
    # Beta(1,4) on the chance of a change in a block. Only earlier inferred
    # changes count. Denominator 16*(5+block) is independent of observations.
    return np.stack([2*H*(4+block-observed),1+observed],axis=1).astype('i4')


def _denoms(block):
    mass = 2*H*(5+block)
    return np.array([mass,1,PATHS,2*H*5,mass,1],dtype='i8')


def _votes(endpoint,weights,cuda):
    """Sum integer masses before seeing the outcome. First three paths are constant."""
    if cuda:
        import torch
        stack = lambda xs,axis: torch.stack(xs,dim=axis)
        tally = lambda x: x.sum(dim=1,dtype=torch.int32)
        integer = lambda x: x.int()
    else:
        stack = np.stack
        tally = lambda x: x.sum(axis=1,dtype=np.int32)
        integer = lambda x: x.astype('i4')
    stay,change = [weights[:,i,None,None] for i in (0,1)]
    a,b,c = (endpoint[:,i] for i in range(3))
    fields = []
    for value in range(3):
        base = integer(a==value)
        other = integer(b==value)+integer(c==value)
        switched = tally(endpoint[:,1:]==value)
        # A three-way tie defaults to empty, as in 086.
        majority = base+other>=2
        if value==0:
            majority = majority | ((a!=b)&(a!=c)&(b!=c))
        fields.append(stack([base*stay+switched*change, base, base+switched,
                             base*(2*H*4)+switched, base*stay+other*(H*change),
                             integer(majority)],1))
    return stack(fields,2)


def _branch(lut,shifts,x,rain,cmd,codes,weights,cuda):
    """Every branch is forced on its own preceding frame, never a reference frame."""
    shape = (H,len(x),PATHS,SIDE,SIDE)
    if cuda:
        import torch
        table,frame,drops,actions,law,w = [
            torch.as_tensor(v,device='cuda') for v in (lut,x,rain,cmd,codes,weights)]
        frame = frame[:,None].expand(*shape[1:])
        out = torch.empty(shape,dtype=torch.uint8,device='cuda')
    else:
        table,drops,actions,law,w = lut,rain,cmd,codes,weights
        frame = np.broadcast_to(x[:,None],shape[1:])
        out = np.empty(shape,np.uint8)
    for j in range(H):
        if cuda:
            forced = frame.contiguous().clone()
            forced[...,1,1:-1].masked_fill_(drops[j,:,None,:],1)
            forced[...,-2,1:-1] = 0
            flat = forced.flatten(-2)
            key = torch.zeros_like(flat,dtype=torch.int32)
        else:
            flat = flow._force(frame[:,:,None],drops[j]).reshape(len(x),PATHS,-1)
            key = np.zeros(flat.shape,np.int32)
        for lag in shifts:
            key *= 3
            if lag=='material':
                key += law[j,:,:,None]
            elif lag is None:
                key += actions[j,:,None,None]
            else:
                key += torch.roll(flat,-lag,-1) if cuda else np.roll(flat,-lag,-1)
        if cuda:
            frame = table.index_select(0,key.flatten().long()).reshape_as(frame)
        else:
            frame = table[key].reshape(shape[1:])
        out[j] = frame
    votes = _votes(out[-1],w,cuda)
    if cuda:
        return out.cpu().numpy(),votes.cpu().numpy()
    return out,votes


def _commit(forecast,x,rain,cmd,memory,block,observed,digest):
    paths,votes = forecast(x,rain,cmd,_paths(memory),_weights(block,observed))
    _check((votes>=0).all() and (votes.sum(2)==_denoms(block)[None,:,None,None]).all(),
           'probability mass')
    votes.setflags(write=False)
    digest.update(paths)
    digest.update(votes.astype('<i4',copy=False))
    return votes


def _counts(votes,block,truth,vary):
    """Score the final frame. Return per-board integer sums for both masks."""
    v,y,mask = map(flow._inside,(votes,truth,vary))
    rows = [[np.full(len(y),flow.INSIDE),mask.sum((1,2))]]
    for j,d in enumerate(_denoms(block)):
        mass = v[:,j].astype('i8')
        correct = mass.argmax(1)==y
        error = ((mass - d*(np.arange(3)[None,:,None,None]==y[:,None]))**2).sum(1)
        for field in (correct,error):
            rows.append([field.sum((1,2)),(field*mask).sum((1,2))])
    return np.stack(rows,axis=-1).transpose(1,0,2)


def _experiment(seed,n,steps,forecast):
    start,rain,cmd = switch._public(seed,n,steps)
    initial,both = switch._laws(seed,n,steps)
    laws = np.ascontiguousarray(both[:,:n])
    predictions,truth = sha256(),sha256()
    errors,blocks = [],[]

    def observe(x,j,material):
        options = forecast(x,rain[j:j+1],cmd[j:j+1])
        predictions.update(options)
        seen,mask = switch._reference(x,rain[j],cmd[j],material)
        truth.update(seen)
        inferred,err = switch._observe(options[0],seen)
        errors.append(err)
        return seen,mask,inferred

    frame,_,memory = observe(start,0,initial)
    observed = np.zeros(n,dtype='i4')
    for b in range(steps//H):
        begin = 1+b*H
        # This call has no access to the hidden schedule or the sensitive mask.
        locked = _commit(forecast,frame,rain[begin:begin+H],cmd[begin:begin+H],
                         memory,b,observed,predictions)
        changed = np.zeros(n,bool)
        for j in range(begin,begin+H):
            frame,mask,new = observe(frame,j,laws[j-1])
            changed |= new!=memory
            memory = new
        blocks.append(_counts(locked,b,frame,mask))
        observed += changed
    log = np.stack(errors).astype('<u2')
    return dict(start_sha256=sha256(start).hexdigest(),rain_sha256=sha256(rain).hexdigest(),
                action_sha256=sha256(cmd).hexdigest(),law_sha256=sha256(laws).hexdigest(),
                forecast_sha256=predictions.hexdigest(),truth_sha256=truth.hexdigest(),
                errors=b64encode(log.tobytes()).decode('ascii'),
                blocks=np.stack(blocks,axis=1).tolist())


def _summarize(raw,keep):
    den = np.stack([_denoms(j) for j in range(raw.shape[1])])
    support = (raw[...,0]*keep).sum(1)
    _check((support>0).all(),'paired support')
    stats = dict(blocks=int(keep.sum()),cells=int(support.sum()))
    for field,values in [('accuracy',raw[...,1::2]),('brier',raw[...,2::2]/(2*den**2))]:
        # Form the cell-weighted ratio per independent board before pairing.
        score = (values*keep[...,None]).sum(1)/support[:,None]
        stats[field] = {k:float(v.mean()) for k,v in zip(METHODS,score.T)}
        diff = score[:,0:1]-score
        if field=='brier':
            diff = -diff
        stats['paired_'+field] = {k:hidden._paired(v) for k,v in zip(METHODS[1:],diff.T[1:])}
    return stats


def _stats(r,scored):
    seed,n,steps = r['seed'],r['boards'],r['steps']
    initial,laws = switch._laws(seed,n,steps)
    change,_ = switch._ages(initial,laws)
    cross = change.reshape(-1,H,n).sum(1).T
    _check(cross.max()<=1 and (cross.sum(1)==3).all(),'switch schedule')
    log = np.frombuffer(b64decode(r['errors'],validate=True),dtype='<u2').reshape(steps+1,n,3)
    _check(log.max()<=flow.INSIDE,'observation errors')
    ids = log.argmin(2)
    empirical = (ids[1:]!=ids[:-1]).reshape(-1,H,n).any(1).T
    prior = empirical.cumsum(1)-empirical
    risk = (1+prior)/(5+np.arange(steps//H))
    memory = dict(calibration=float((ids[0]==initial).mean()),
                  accuracy=float((ids[1:]==laws[:,:n]).mean()),
                  true_changes=int(cross.sum()),inferred_changes=int(empirical.sum()),
                  false_alarms=int((empirical & (cross==0)).sum()),
                  mean_risk=float(risk.mean()),risk_by_block=risk.mean(0).tolist())
    rows = np.asarray(r['blocks'])
    _check(rows.shape==(n,steps//H,2,WIDTH) and rows.dtype.kind=='i' and
           rows.min()>=0 and rows.max()<=2*flow.INSIDE*(2*H*(5+steps//H))**2 and
           (rows[:,:,0,0]==flow.INSIDE).all(),'block counts')
    # The complement of the law-sensitive mask must itself have valid scores.
    checks = np.stack([rows[:,:,1],rows[:,:,0]-rows[:,:,1]],axis=2)
    num,hits,err = checks[...,0:1],checks[...,1::2],checks[...,2::2]
    den = np.stack([_denoms(j) for j in range(steps//H)])[:,None]
    _check((checks>=0).all() and (hits<=num).all() and (err<=2*den**2*num).all() and
           (err%2==0).all() and (2*err>=(num-hits)*den**2).all() and
           (err[...,[1,5]]==2*(num-hits[...,[1,5]])).all(),'score bounds')
    summaries = {}
    for name,keep in [('overall',cross>=0),('disrupted',cross==1),('uninterrupted',cross==0)]:
        summaries[name] = {k:_summarize(rows[:,:,i],keep)
                           for i,k in enumerate(('interior','sensitive'))}
    decision = None
    if scored:
        all_gains = summaries['overall']['sensitive']['paired_brier']
        stable = summaries['uninterrupted']['sensitive']['paired_accuracy']['single']
        decision = dict(overall=all(all_gains[k]['supported'] for k in ('single','uniform')),
                        disrupted=summaries['disrupted']['sensitive']['paired_brier']['single']['supported'],
                        interior=summaries['overall']['interior']['paired_brier']['single']['supported'],
                        stable=stable['gain']-2*stable['se']>-.01)
        decision['passed'] = all(decision.values())
        # These comparisons attribute a gain separately to learning the risk
        # and to branching inside the horizon. Neither follows from a main pass.
        decision['learned_risk'] = all_gains['fixed']['supported']
        decision['branch_timing'] = all_gains['constant_three']['supported']
    return dict(memory=memory,decision=decision,**summaries)


def _evidence(r):
    return shared_run.digest({k:r[k] for k in ('start_sha256','rain_sha256','action_sha256',
        'law_sha256','forecast_sha256','truth_sha256','rule_sha256','errors','blocks')})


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

    def forecast(x,rain,cmd,*branch):
        nonlocal cells
        args = (lut,shifts,x,rain,cmd)
        values = {}
        for device in times:
            if branch:
                value,ns = shared_run.timed(device,_branch,*args,*branch,device=='cuda')
            else:
                f = switch._cpu if device=='cpu' else switch._cuda
                path,ns = shared_run.timed(device,f,*args)
                value = (path,)
            values[device] = value
            times[device] += ns
        cpu = values['cpu']
        if 'cuda' in times:
            _check(all(np.array_equal(a,b) for a,b in zip(cpu,values['cuda'])),
                   'all forecast cells and integer masses')
        cells += cpu[0].size
        return cpu if branch else cpu[0]

    data = _experiment(seed,n,steps,forecast)
    r = dict(train=train*6*hidden.CELLS,test=cells,seed=seed,boards=n,steps=steps,
             side=SIDE,fit_seed=fit_seed,offsets=offsets,rollout_ns=times,
             rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,**data)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,result,models,selection):
    """Reconstruct schedules, inferred risk, paired errors and all decisions."""
    r = result
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['test']==n*SIDE**2*(3+(3+PATHS)*steps) and r['rule_bytes']==flow.KEYS,'dimensions')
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
    start,rain,cmd = switch._public(seed,n,steps)
    laws = np.ascontiguousarray(switch._laws(seed,n,steps)[1][:,:n])
    for key,a in zip(('start','rain','action','law'),(start,rain,cmd,laws)):
        _check(sha256(a).hexdigest()==r[key+'_sha256'],'schedule')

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
