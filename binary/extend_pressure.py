"""093. Does keeping compiled rules protect recall under a fixed memory cap?"""
from base64 import b64decode,b64encode
from hashlib import sha256
from math import isclose
import re

import numpy as np

import continual_memory as mem
import continual_recall as old
import extend_slots as slots
import frontier_flow as flow
import next_hidden as hidden
import shared_run


SIZES = dict(smoke=(16,4,4),pilot=(32,6,5),full=(128,24,5))
SIDE,INTERVALS = flow.SIDE,13
METHODS = slots.METHODS
# True motion, then ordinary hits and union, probe hits and union, packed
# choice/create/write flags and minimum error for each method and step.
WIDTH = 1+6*len(METHODS)


def _check(ok,field):
    if not ok:
        raise ValueError('Invalid pressure study '+field)


def _public(seed,n,steps):
    x,rain,_ = flow.inputs(seed,n,steps)
    first = np.random.default_rng([seed,93001]).integers(2,size=((steps+1)//2,n),dtype='u1')
    return x,rain,np.stack([first,1-first],axis=1).reshape(-1,n)[:steps]


def _laws(seed,n,dwell):
    """One hidden order of introduction and an independently drawn return order."""
    rng = np.random.default_rng([seed,93002])
    laws = np.empty((INTERVALS*dwell,n),np.uint8)
    segments = np.empty_like(laws)
    for i in range(n):
        lengths = dwell+rng.permutation([-1,0,1]*4+[0])
        codes = np.empty(INTERVALS,np.uint8)
        codes[::2] = np.r_[rng.permutation(3),rng.permutation(3),rng.integers(3)]
        codes[1::2] = np.r_[rng.permutation([3,4,5]),rng.permutation([3,4,5])]
        laws[:,i] = np.repeat(codes,lengths)
        segments[:,i] = np.repeat(np.arange(INTERVALS),lengths)
    return laws,segments


def _rise(frame):
    """Scorer only. Grains rise into the cell above when free, independent of command."""
    out = frame.copy()
    move = (frame[:,1:]==1) & (frame[:,:-1]==0)
    out[:,1:][move] = 0
    out[:,:-1][move] = 1
    return out


def _reference(forced,cmd,law):
    # Only the scorer obtains the law. The bank never sees this code.
    out = np.empty_like(forced)
    idx = law==5
    out[idx] = _rise(forced[idx])
    out[~idx] = old._reference(forced[~idx],cmd[~idx],law[~idx])
    return out


def _experiment(seed,n,dwell,banks):
    steps = INTERVALS*dwell
    frame,rain,commands = _public(seed,n,steps)
    laws,_ = _laws(seed,n,dwell)
    truth,forecast = sha256(),sha256()
    log = np.zeros((steps,n,WIDTH),np.uint16)
    retained = {}
    for t in range(steps):
        forced = old._force(frame,rain[t])
        locked = {k:b.predict(forced,commands[t]) for k,b in banks.items()}
        for pred,_ in locked.values():
            forecast.update(pred)
        seen = _reference(forced,commands[t],laws[t])
        truth.update(seen)
        active = flow._inside(frame)!=flow._inside(seen)
        log[t,:,0] = active.sum((1,2))
        following = {}
        if t+1<steps:
            source = old._force(seen,rain[t+1])
            for k,b in banks.items():
                following[k] = old._retained(b,locked[k][1],seen,source,commands[t+1])
                forecast.update(following[k])
        for j,(k,b) in enumerate(banks.items()):
            pred,pending = locked[k]
            row = log[t,:,1+6*j:7+6*j]
            row[:,0],row[:,1] = old._motion(active,pred,seen)
            if t:
                row[:,2],row[:,3] = old._motion(active,retained[k],seen)
            info = b.observe(pending,seen)
            row[:,4] = info['choice'] + 8*info['created'] + 16*info['updated']
            row[:,5] = info['error']
        frame,retained = seen,following
    return dict(log=b64encode(log.astype('<u2').tobytes()).decode('ascii'),
                truth_sha256=truth.hexdigest(),forecast_sha256=forecast.hexdigest())


def _summary(active,rows,mask,probe=False):
    i = 2 if probe else 0
    hit,union = [np.where(mask[:,:,None],rows[:,:,:,j],0).sum(0) for j in (i,i+1)]
    _check((union>0).all() and mask.any(0).all(),'paired support')
    scores = hit/union
    return dict(transitions=int(mask.sum()),
                activity=float((active*mask).sum()/(mask.sum()*flow.INSIDE)),
                motion={k:float(v.mean()) for k,v in zip(METHODS,scores.T)},
                paired={k:hidden._paired(scores[:,0]-v) for k,v in
                        zip(METHODS,scores.T) if k!='compact3'})


def _retention(flags,laws,new,back,first,end):
    """Tag an original learned slot. Distinguish a replacement from a refinement."""
    steps,n = flags.shape
    choice,add,write = flags%8,(flags&8)!=0,(flags&16)!=0
    time = np.arange(steps)[:,None]
    replaced,pristine = [],[]
    for code in (3,4,5):
        saved = np.argmax(new & end & (laws==code),axis=0)
        again = np.argmax(back & first & (laws==code),axis=0)
        slot = choice[saved,np.arange(n)]
        between = (choice==slot) & (time>saved)
        displaced = (between & add & (time<again)).any(0)
        changed = (between & write & (time<=again)).any(0)
        reused = choice[again,np.arange(n)]==slot
        replaced.append((slot>=3) & displaced)
        pristine.append((slot>=3) & ~changed & reused)
    return np.stack(replaced),np.stack(pristine)


def _stats(r,scored):
    n,steps = r['boards'],r['steps']
    x = np.frombuffer(b64decode(r['log'],validate=True),dtype='<u2').reshape(steps,n,WIDTH)
    active = x[:,:,0]
    rows = x[:,:,1:].reshape(steps,n,len(METHODS),6)
    _check(x.max()<=flow.INSIDE and not rows[0,:,:,2:4].any(),'cell counts')
    for i in (0,2):
        hit,union = rows[i//2:,:,:,i],rows[i//2:,:,:,i+1]
        actual = active[i//2:,:,None]
        _check((hit<=actual).all() and (union>=actual).all(),'motion bounds')
    laws,seg = _laws(r['seed'],n,steps//INTERVALS)
    commands = _public(r['seed'],n,steps)[2]
    first = np.vstack([np.ones(n,bool),seg[1:]!=seg[:-1]])
    second = np.vstack([np.zeros(n,bool),first[:-1]])
    end = np.vstack([first[1:],np.ones(n,bool)])
    late = end | np.vstack([end[1:],np.zeros(n,bool)])
    familiar = laws<3
    new = ~familiar & (seg<7)
    back = ~familiar & (seg>=7)
    remembered = {}
    for i,(name,(capacity,compact)) in enumerate(METHODS.items()):
        flags = rows[:,:,i,4]
        created,updated = flags&8!=0,flags&16!=0
        record = r['memory'][name]
        totals = slots.replay(rows[:,:,i,4:],commands,capacity,compact)
        _check(totals.sum()==record['creations'] and updated.sum()==record['updates']
               and np.minimum(totals,capacity).sum()==record['occupied'],'slot history')
        evicted,pristine = _retention(flags,laws,new,back,first,end)
        remembered[name] = dict(returns=3*n,displaced_before_return=int(evicted.sum()),
            boards_with_displacement=int(evicted.any(0).sum()),
            pristine_returns=int(pristine.sum()),pristine_by_law=pristine.sum(1).tolist(),
            replacements=int(np.maximum(totals-capacity,0).sum()),
            created_on_return=int(created[back].sum()),writes_on_return=int(updated[back].sum()),
            familiar_false_rate=float(created[familiar].mean()))
    masks = dict(all_steps=laws>=0,first_late=new & late,return_surprise=back & first,
                 return_next=back & second,return_late=back & late,familiar_settled=familiar & ~first)
    summary = {k:_summary(active,rows,m) for k,m in masks.items()}
    for name,m in [('strict',back),('diagonal',back & (laws==3)),
                   ('lateral',back & (laws==4)),('rise',back & (laws==5)),('first_probe',new)]:
        summary[name] = _summary(active,rows,m & second,True)
    decision = None
    if scored:
        strict = summary['strict']
        room = strict['paired']['dense3']
        online = summary['return_next']
        main = remembered['compact3']
        decision = dict(
            pressure=remembered['dense2']['boards_with_displacement']==n,
            learning=summary['first_late']['motion']['compact3']>=.80,
            strict=strict['motion']['compact3']>=.80 and
                   all(strict['paired'][k]['supported'] for k in ('dense2','compact2')),
            roomy=room['gain']-2*room['se']>-.02,
            retained=main['pristine_returns']>=.90*main['returns'],
            online=online['motion']['compact3']>=.80 and online['paired']['dense2']['supported'],
            familiar=summary['familiar_settled']['motion']['compact3']>=.90 and
                     main['familiar_false_rate']<=.01,
            activity=summary['all_steps']['activity']>=.05)
        decision['passed'] = all(decision.values())
    return dict(summary=summary,remembered=remembered,decision=decision)


def _schedule(seed,n,dwell):
    h = sha256()
    for a in (*_public(seed,n,INTERVALS*dwell),*_laws(seed,n,dwell)):
        h.update(a)
    return h.hexdigest()


def _evidence(r):
    return shared_run.digest(dict(
        records={k:r[k] for k in ('rule_sha256','truth_sha256','forecast_sha256',
                                    'schedule_sha256','log','budget')},
        banks={k:{field:v for field,v in bank.items() if field!='timings_ns'}
               for k,bank in r['memory'].items()}))


def run(stage,seed,ex):
    train,n,dwell = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    model,offsets,_ = hidden._fit(ex,fit_seed,train)
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and
               ex.records['conditional']['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    lut = flow.compile_rule(model)
    shifts = [v for v in flow._shifts(offsets) if v!='material']
    banks = {k:(slots.Compact if a else mem.Bank)(ex.backend.devices,lut,shifts,n,capacity=c)
             for k,(c,a) in METHODS.items()}
    data = _experiment(seed,n,dwell,banks)
    records = {k:slots.record(b,METHODS[k][1]) for k,b in banks.items()}
    r = dict(train=train*6*hidden.CELLS,test=sum(v['lookup_cells'] for v in records.values()),
             seed=seed,boards=n,steps=INTERVALS*dwell,side=SIDE,fit_seed=fit_seed,offsets=offsets,
             budget=slots.BUDGET,rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,
             memory=records,schedule_sha256=_schedule(seed,n,dwell),**data)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,r,models,selection):
    train,n,dwell = SIZES[stage]
    steps = INTERVALS*dwell
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['test']==22*n*SIDE**2*(2*steps-1) and r['rule_bytes']==flow.KEYS and
           r['budget']==slots.BUDGET,'dimensions')
    offsets = r['offsets']
    _check(len(set(offsets))==len(offsets)==10 and 0<=min(offsets)<=max(offsets)<=256
           and selection==[dict(seed=fit_seed,rows=8192,candidates=257,selected=offsets)],'selection')
    _check(set(models)=={'conditional'},'model names')
    base = models['conditional']
    _check(base['train']==r['train'] and base['score_rows']==flow.KEYS and
           base['vote_entries']==3*flow.KEYS and base['input_width']==11 and
           base['target_bytes']==[0,1,2] and base['model']['tables']==11,'base')
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and base['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    _check(set(r['memory'])==set(METHODS),'methods')
    for k,(capacity,compact) in METHODS.items():
        slots.verify(r['memory'][k],n,capacity,compact,steps,list(base['predict_ns']))
    for k in ('truth','rule','forecast'):
        _check(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']),'digest')
    _check(_schedule(seed,n,dwell)==r['schedule_sha256'] and
           _evidence(r)==r['evidence_sha256'],'evidence')

    def match(a,b):
        if isinstance(b,dict):
            _check(a.keys()==b.keys(),'statistic keys')
            for k,v in b.items():
                match(a[k],v)
        elif isinstance(b,float):
            _check(isclose(a,b,abs_tol=1e-12,rel_tol=0),'statistic')
        else:
            _check(type(a)==type(b) and a==b,'decision or count')
    for k,v in _stats(r,stage=='full').items():
        match(r[k],v)
