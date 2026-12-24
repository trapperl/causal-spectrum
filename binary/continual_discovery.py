"""091. When to learn a new rule in a stream of familiar changes."""
from base64 import b64decode, b64encode
from hashlib import sha256
from math import isclose
import re

import numpy as np

import adapt_novel as novel
import continual_memory as mem
import frontier_flow as flow
import next_hidden as hidden
import shared_run


# Number of 081 training boards, matched test pairs and online transitions.
SIZES = dict(smoke=(16,6,20),pilot=(32,8,24),full=(128,24,32))
SIDE = flow.SIDE
HOLD = 4


def _check(ok,field):
    if not ok:
        raise ValueError('Invalid discovery study '+field)


def _public(seed,stream,n,steps):
    """The same interventions for both twins, sampled apart from the schedule."""
    child = int(np.random.SeedSequence([seed,stream]).generate_state(1)[0])
    start,rain,_ = flow.inputs(child,n,steps)
    first = np.random.default_rng([child,91003]).integers(2,size=(steps//2,n),dtype='u1')
    cmd = np.stack([first,1-first],axis=1).reshape(steps,n)
    return np.tile(start,(2,1,1)),np.tile(rain,(1,2,1)),np.tile(cmd,(1,2))


def _laws(seed,n,steps):
    """Scorer only. Each twin has three changes at the same random times."""
    rng = np.random.default_rng([seed,91004])
    gap = (steps-8)//6
    start = rng.integers(3,size=n,dtype='u1')
    laws = np.broadcast_to(start,(steps,n)).copy()
    time = np.arange(steps)[:,None]
    for i in (1,3,5):
        at = rng.integers(i*gap,(i+1)*gap if i!=5 else steps-7,size=n)
        jump = rng.integers(1,3,size=n,dtype='u1')
        laws = (laws + (time>=at)*jump)%3
    laws = np.tile(laws,(1,2))
    # Randomly choose the twin that receives the novel law at the third switch.
    treatment = np.arange(n)+n*rng.integers(2,size=n)
    laws[:,treatment] = np.where(time>=at,3,laws[:,treatment])
    return laws,treatment,at


def _reference(forced,cmd,law):
    """No simulated outcome or diagnostic mask is provided before commitment."""
    seen = np.empty_like(forced)
    mask = np.zeros_like(forced,dtype=bool)
    for k in range(4):
        idx = law==k
        if idx.any():
            if k==3:
                seen[idx],mask[idx] = novel._reference(forced[idx],cmd[idx])
            else:
                seen[idx] = hidden._step(forced[idx],cmd[idx],k)
    return seen,mask


def _pack(a):
    # C-order little-endian uint16. Counts use (step,twin,089 metric),
    # events use (step,bank,twin,field). First n twin indices pair with last n.
    _check(a.max()<=65535 and a.min()>=0,'count width')
    return b64encode(a.astype('<u2').tobytes()).decode('ascii')


def _unpack(s,shape):
    return np.frombuffer(b64decode(s,validate=True),dtype='<u2').reshape(shape).astype(np.int64)


BANKS = dict(adaptive=(4,False),masked=(4,True),familiar=(0,False))
FIELDS = ('choice','created','updated','error')


def _experiment(seed,n,steps,banks):
    laws,_,onset = _laws(seed,n,steps)
    truth,schedule = sha256(),sha256()
    schedule.update(laws)
    events,records = [],[]

    def play(stream,sequence,learn):
        frame,rain,commands = _public(seed,stream,n,len(sequence))
        for a in (frame,rain,commands):
            schedule.update(a)
        for t,(drops,cmd,law) in enumerate(zip(rain,commands,sequence,strict=True)):
            forced = flow._force(frame[:,None,None],drops)[:,0,0]
            forecasts = [b.predict(forced,cmd) for b in banks]
            locked = np.stack([pred for pred,_ in forecasts]+[frame])
            locked.setflags(write=False)
            if learn:
                # Both forecasts must agree even on the very first novel step.
                same = np.flatnonzero(t<=onset)
                _check(np.array_equal(locked[:,same],locked[:,same+n]),'twin predictions')
            seen,mask = _reference(forced,cmd,law)
            truth.update(seen)
            before = np.broadcast_to(frame,locked.shape)
            records.append(novel._counts(frame,seen,mask,before,locked))
            if learn:
                info = [b.observe(v[1],seen) for b,v in zip(banks,forecasts,strict=True)]
                events.append(np.stack([np.stack([item[k] for k in FIELDS],axis=1)
                                        for item in info]))
            frame = seen

    play(91001,laws,True)
    frozen = [b.freeze() for b in banks]
    play(91002,np.broadcast_to(laws[-1],(HOLD,2*n)),False)
    _check([b.freeze() for b in banks]==frozen,'transfer mutation')
    return dict(truth_sha256=truth.hexdigest(),schedule_sha256=schedule.hexdigest(),
                frozen=frozen,counts=_pack(np.stack(records)),events=_pack(np.stack(events)))


def _motion(totals,length):
    active = totals[:,0]
    _check((active>0).all(),'active support')
    score = totals[:,2::3]/totals[:,3::3]
    return dict(activity=float(active.mean()/(length*flow.INSIDE)),
                movement={k:float(a.mean()) for k,a in zip(novel.METHODS,score.T,strict=True)},
                paired_movement={k:hidden._paired(score[:,0]-a)
                                 for k,a in zip(novel.METHODS[1:],score.T[1:],strict=True)})


def _detection(log,laws,ids,onset):
    choice,created,updated,error = log.transpose(2,0,1)
    new = created[:,ids].astype(bool)
    delays = []
    for t,col in zip(onset,new.T,strict=True):
        hits = np.flatnonzero(col[t:])
        delays.append(int(hits[0]+1) if len(hits) else None)
    switch = np.zeros_like(laws,dtype=bool)
    switch[1:] = laws[1:]!=laws[:-1]
    other = (ids+len(ids))%(2*len(ids))
    # Count each familiar observation exactly once on the all-familiar twin.
    # The novel twin's identical prefix is checked separately.
    result = {}
    for field,mask in [('switch',switch[:,other]),('stable',~switch[:,other])]:
        events = created[:,other][mask]
        result[field] = dict(steps=int(events.size),false=int(events.sum()),
                             rate=float(events.mean()))
    on = laws[:,ids]==3
    allocations = (new & on).sum(0)
    return dict(**result,lag=delays,after_one=delays.count(1)/len(ids),
                after_two=sum(d in (1,2) for d in delays)/len(ids),
                missed=delays.count(None),repeated=float((allocations>1).mean()),
                novel_creations=int(allocations.sum()),novel_updates=int(updated[:,ids][on].sum()),
                familiar_choice=float((choice[:,other]==laws[:,other]).mean()),
                familiar_error=float(error[:,other].mean()/flow.INSIDE),
                surprise_error=float(error[onset,ids].mean()/flow.INSIDE))


def _stats(r,scored):
    n,steps,seed = r['boards'],r['steps'],r['seed']
    laws,ids,onset = _laws(seed,n,steps)
    other = (ids+n)%(2*n)
    data = _unpack(r['counts'],(steps+HOLD,2*n,novel.WIDTH))
    events = _unpack(r['events'],(steps,len(BANKS),2*n,len(FIELDS)))
    expected = np.concatenate((laws,np.broadcast_to(laws[-1],(HOLD,2*n))))
    active,unfamiliar = data[...,0:1],data[...,1:2]
    hits,union,right = data[...,2::3],data[...,3::3],data[...,4::3]
    _check(data.max()<=flow.INSIDE and np.array_equal(unfamiliar[...,0]>0,expected==3)
           and (hits<=active).all() and (union>=active).all() and (hits<=union).all()
           and (right<=unfamiliar).all() and not hits[...,-1].any()
           and np.array_equal(union[...,-1:],active),'scoring bounds')
    before = np.arange(steps)[:,None]<onset
    _check(np.array_equal(data[:steps,ids][before],data[:steps,other][before])
           and all(np.array_equal(log[:,ids][before],log[:,other][before])
                   for log in events.transpose(1,0,2,3)),'identical twin history')
    commands = _public(seed,91001,n,steps)[2]
    for j,(capacity,masked_flag) in enumerate(BANKS.values()):
        mem.replay(*events[:,j].transpose(2,0,1),commands,capacity,masked_flag)
    detection = _detection(events[:,0],laws,ids,onset)
    masked = _detection(events[:,1],laws,ids,onset)
    def age(t):
        return data[onset+t,ids]
    curve = [novel._summary(age(t),1) for t in range(4)]
    late = data[steps-2:steps,ids].sum(0)
    gain = hidden._paired(late[:,4]/late[:,1]-age(0)[:,4]/age(0)[:,1])
    final = novel._summary(late,2)
    held = novel._summary(data[steps:,ids].sum(0),HOLD)
    known = _motion(data[steps:,other].sum(0),HOLD)
    familiar_online = _motion(data[:steps,other].sum(0),steps)
    decision = None
    if scored:
        def win(stat,key):
            return stat[key]['adaptive']>=.8 and all(
                stat['paired_'+key][k]['supported'] for k in ('masked','familiar'))
        stability = known['paired_movement']['familiar']
        decision = dict(detect=detection['after_two']>=.90,
                        selective=max(detection[k]['rate'] for k in ('switch','stable'))<=.01,
                        repeated=detection['repeated']<=.10,
                        recovery=final['novel']['adaptive']>=.80 and gain['supported'],
                        transfer=win(held,'novel'),motion=win(held,'movement'),
                        exposure=min(held['activity'],held['prevalence'])>=.05,
                        retention=stability['gain']-2*stability['se']>-.01)
        decision['passed'] = all(decision.values())
    return dict(detection=detection,masked_detection=masked,curve=curve,late=final,late_over_first=gain,
                transfer=held,known_transfer=known,known_online=familiar_online,decision=decision)


def _evidence(r):
    return shared_run.digest(dict(
        hashes={k:r[k] for k in ('rule_sha256','truth_sha256','schedule_sha256',
                                 'frozen','events','counts')},
        trace={k:d['trace_sha256'] for k,d in r['banks'].items()}))


def run(stage,seed,ex):
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    base,offsets,_ = hidden._fit(ex,fit_seed,train)
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and
               ex.records['conditional']['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    lut = flow.compile_rule(base)
    shifts = [lag for lag in flow._shifts(offsets) if lag!='material']
    banks = {k:mem.Bank(ex.backend.devices,lut,shifts,2*n,capacity=c,masked=m)
             for k,(c,m) in BANKS.items()}
    data = _experiment(seed,n,steps,list(banks.values()))
    records = {k:b.record() for k,b in banks.items()}
    r = dict(train=train*6*hidden.CELLS,test=sum(v['lookup_cells'] for v in records.values()),
             seed=seed,boards=n,steps=steps,side=SIDE,fit_seed=fit_seed,offsets=offsets,
             rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,banks=records,**data)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,r,models,selection):
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['test']==17*2*n*SIDE**2*(steps+HOLD) and r['rule_bytes']==flow.KEYS,'dimensions')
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
    for k in ('truth','rule','schedule'):
        _check(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']),'digest')
    _check(set(r['banks'])==set(BANKS) and len(r['frozen'])==len(BANKS)
           and _evidence(r)==r['evidence_sha256'],'evidence')
    events = _unpack(r['events'],(steps,len(BANKS),2*n,len(FIELDS)))
    for j,(k,(capacity,masked)) in enumerate(BANKS.items()):
        bank = r['banks'][k]
        mem.verify(bank,2*n,capacity,masked,steps,steps+HOLD,list(base['predict_ns']))
        _check(bank['state_sha256']==r['frozen'][j] and
               bank['creations']==events[:,j,:,1].sum() and
               bank['updates']==events[:,j,:,2].sum() and
               bank['occupied']==np.minimum(events[:,j,:,1].sum(0),capacity).sum(),'bank history')
    schedule = sha256()
    schedule.update(_laws(seed,n,steps)[0])
    for stream,duration in ((91001,steps),(91002,HOLD)):
        for a in _public(seed,stream,n,duration):
            schedule.update(a)
    _check(r['schedule_sha256']==schedule.hexdigest(),'schedule')

    def match(a,b):
        if isinstance(b,dict):
            _check(a.keys()==b.keys(),'statistic keys')
            for k,v in b.items():
                match(a[k],v)
        elif isinstance(b,list):
            for x,y in zip(a,b,strict=True):
                match(x,y)
        elif isinstance(b,float):
            _check(isclose(a,b,abs_tol=1e-12,rel_tol=0),'statistic')
        else:
            _check(type(a)==type(b) and a==b,'decision or count')
    for k,v in _stats(r,stage=='full').items():
        match(r[k],v)
