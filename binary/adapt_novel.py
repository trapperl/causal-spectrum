"""089. Learn from observed transitions under a fourth, held-out law."""
from hashlib import sha256
from math import isclose
import re

import numpy as np

import adapt_law as learner
import frontier_flow as flow
import next_hidden as hidden
import shared_run


SIZES = dict(smoke=(16,6,4),pilot=(32,8,6),full=(128,24,8))
SIDE, HORIZON = flow.SIDE, 8
METHODS = ('adaptive','masked','familiar','persistence')
WIDTH = 2+3*len(METHODS)
INSIDE = flow._inside


def _check(ok,field):
    if not ok:
        raise ValueError('Invalid novel study '+field)


def _public(seed,stream,n,steps):
    child = int(np.random.SeedSequence([seed,stream]).generate_state(1)[0])
    start,rain,_ = flow.inputs(child,n,steps)
    rng = np.random.default_rng([child,89003])
    first = rng.integers(2,size=(steps//2,n),dtype=np.uint8)
    cmd = np.stack([first,1-first],axis=1).reshape(steps,n)
    return start,rain,cmd


def _reference(forced,cmd):
    """Scorer only. Pure diagonal drift with clearance, no vertical fallback."""
    out = forced.copy()
    for bit,d in enumerate((-1,1)):
        empty = forced==0
        side = np.roll(empty,-d,axis=2)
        move = (forced==1) & side & np.roll(side,-1,axis=1) & (cmd==bit)[:,None,None]
        out[move] = 0
        out[np.roll(move,(1,d),axis=(1,2))] = 1
    # All three true familiar transitions must disagree with the new answer.
    novel = np.ones_like(out,dtype=bool)
    for code in range(3):
        novel &= hidden._step(forced,cmd,code)!=out
    return out,novel


def _counts(old,new,novel,before,after):
    x,y,v,b,a = map(INSIDE,(old,new,novel,before,after))
    active = x!=y
    cols = [active,v]
    for prev,pred in zip(b,a,strict=True):
        good = pred==y
        cols.extend([active & good & (prev==x),active | (pred!=prev),v & good])
    return np.stack([z.sum((1,2)) for z in cols],axis=1)


def _experiment(seed,n,steps,model):
    truth = sha256()
    schedule = sha256()

    def inputs(stream,duration):
        args = _public(seed,stream,n,duration)
        for a in args:
            schedule.update(a)
        return args

    def forecast(frames,drops,cmd):
        forced = flow._force(frames.transpose(1,0,2,3)[:,:,None],drops)[:,:,0].transpose(1,0,2,3)
        preds,pending = model.predict(np.ascontiguousarray(forced),cmd)
        return forced[0],preds,pending

    def observed(start,rain,commands,learn):
        frame = start
        records = []
        for drops,cmd in zip(rain,commands,strict=True):
            frames = np.stack([frame]*3)
            source,pred,pending = forecast(frames,drops,cmd)
            locked = np.concatenate([pred,frame[None]])
            locked.setflags(write=False)
            seen,novel = _reference(source,cmd)
            truth.update(seen)
            records.append(_counts(frame,seen,novel,np.stack([frame]*4),locked))
            if learn:
                model.observe(tuple(map(INSIDE,pending)),INSIDE(seen))
            previous,frame = frame,seen
        return np.stack(records,axis=1),previous,frame,novel

    online,_,_,_ = observed(*inputs(89001,steps),True)
    frozen = model.freeze()
    start,rain,commands = inputs(89002,HORIZON)
    # Lock the entire uncorrected path before revealing any transfer outcomes.
    path = np.stack([start]*3)
    for drops,cmd in zip(rain,commands,strict=True):
        _,pred,_ = forecast(path,drops,cmd)
        previous,path = path,pred
    before = np.concatenate([previous,start[None]])
    after = np.concatenate([path,start[None]])
    before.setflags(write=False)
    after.setflags(write=False)
    transfer,old,new,mask = observed(start,rain,commands,False)
    free = _counts(old,new,mask,before,after)
    _check(model.freeze()==frozen,'transfer mutation')
    return dict(online=online.tolist(),transfer=transfer.tolist(),open_eight=free.tolist(),
                schedule_sha256=schedule.hexdigest(),truth_sha256=truth.hexdigest(),
                frozen_sha256=frozen,trace_sha256=model.trace.hexdigest())


def _summary(counts,duration):
    active,novel = counts[:,:2].T
    limit = flow.INSIDE*duration
    _check((active>0).all() and (novel>0).all() and (counts<=limit).all(),'scoring support')
    motion,accuracy = {},{}
    result = dict(activity=float(active.mean()/limit),prevalence=float(novel.mean()/limit))
    for i,k in enumerate(METHODS):
        hit,union,right = counts[:,2+3*i:5+3*i].T
        _check((hit<=active).all() and (union>=active).all() and (right<=novel).all(),'score bounds')
        motion[k] = hit/union
        accuracy[k] = right/novel
    _check(not motion['persistence'].any(),'persistence movement')
    for name,scores in [('movement',motion),('novel',accuracy)]:
        result[name] = {k:float(a.mean()) for k,a in scores.items()}
        result['paired_'+name] = {k:hidden._paired(scores['adaptive']-scores[k]) for k in METHODS[1:]}
    return result


def _stats(r,scored):
    n,steps = r['boards'],r['steps']
    online,transfer,free = map(np.asarray,(r['online'],r['transfer'],r['open_eight']))
    for a,shape in [(online,(n,steps,WIDTH)),(transfer,(n,HORIZON,WIDTH)),(free,(n,WIDTH))]:
        _check(a.shape==shape and a.dtype.kind in 'iu' and a.min()>=0 and
               a.max()<=flow.INSIDE,'counts')
    _check(np.array_equal(free[:,:2],transfer[:,-1,:2]),'same terminal transition')
    curves = [_summary(a,1) for a in online.transpose(1,0,2)]
    for a in transfer.transpose(1,0,2):
        _summary(a,1)
    last = online[:,-2:].sum(1)
    gain = hidden._paired(last[:,4]/last[:,1]-online[:,0,4]/online[:,0,1])
    late = _summary(last,2)
    held = _summary(transfer.sum(1),HORIZON)
    open_loop = _summary(free,1)
    decision = None
    if scored:
        def win(row,key):
            return row[key]['adaptive']>=.80 and all(
                v['supported'] for v in row['paired_'+key].values())
        decision = dict(learning=gain['supported'] and win(late,'novel'),
                        transfer=win(held,'novel'), motion=win(held,'movement'),
                        exposure=held['prevalence']>=.05 and held['activity']>=.05)
        decision['passed'] = all(decision.values())
    return dict(curve=curves,late=late,late_over_first=gain,held=held,
                uncorrected=open_loop,decision=decision)


def _evidence(r):
    return shared_run.digest({k:r[k] for k in ('online','transfer','open_eight','schedule_sha256',
        'truth_sha256','frozen_sha256','trace_sha256','rule_sha256')})


def run(stage,seed,ex):
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    base,offsets,_ = hidden._fit(ex,fit_seed,train)
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and
               ex.records['conditional']['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    lut = flow.compile_rule(base)
    shifts = [lag for lag in flow._shifts(offsets) if lag!='material']
    model = learner.Learner(ex.backend.devices,lut,shifts,n)
    data = _experiment(seed,n,steps,model)
    r = dict(train=train*6*hidden.CELLS,test=5*n*SIDE**2*(steps+2*HORIZON),seed=seed,
             boards=n,steps=steps,side=SIDE,fit_seed=fit_seed,offsets=offsets,
             rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,
             update_rows_per_learner=steps*flow.INSIDE,update_votes=steps*model.counts.size,
             count_bytes_per_learner=model.counts[0].nbytes,lookup_bytes_per_learner=learner.KEYS,
             timings_ns=model.times,**data)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,r,models,selection):
    train,n,steps = SIZES[stage]
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['test']==5*n*SIDE**2*(steps+2*HORIZON) and r['rule_bytes']==flow.KEYS,'dimensions')
    _check(r['update_votes']==steps*2*n*learner.KEYS*3 and
           r['update_rows_per_learner']==steps*flow.INSIDE and
           r['count_bytes_per_learner']==learner.KEYS*3*8 and
           r['lookup_bytes_per_learner']==learner.KEYS,'online footprint')
    offsets = r['offsets']
    _check(len(set(offsets))==len(offsets)==10 and 0<=min(offsets)<=max(offsets)<=256
           and selection==[dict(seed=fit_seed,rows=8192,candidates=257,selected=offsets)],'selection')
    _check(set(models)=={'conditional'},'model names')
    base = models['conditional']
    _check(base['train']==r['train'] and base['score_rows']==flow.KEYS and
           base['vote_entries']==3*flow.KEYS and base['input_width']==11 and
           base['target_bytes']==[0,1,2] and base['model']['tables']==11,'base')
    _check(set(r['timings_ns'])=={'lookup','update'} and
           all(t.keys()==base['predict_ns'].keys() and min(t.values())>0
               for t in r['timings_ns'].values()),'times')
    if stage=='full':
        _check(offsets==flow.FIT_ORDER and base['model']['sha256']==flow.FIT_DIGEST,'081 replay')
    for k in ('truth','rule','frozen','trace'):
        _check(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']),'digest')
    _check(r['evidence_sha256']==_evidence(r),'evidence')
    schedule = sha256()
    for stream,duration in [(89001,steps),(89002,HORIZON)]:
        for a in _public(seed,stream,n,duration):
            schedule.update(a)
    _check(r['schedule_sha256']==schedule.hexdigest(),'schedule')

    def match(a,b):
        if isinstance(b,dict):
            _check(a.keys()==b.keys(),'statistic keys')
            for key,v in b.items():
                match(a[key],v)
        elif isinstance(b,list):
            for x,y in zip(a,b,strict=True):
                match(x,y)
        elif isinstance(b,float):
            _check(isclose(a,b,abs_tol=1e-12,rel_tol=0),'statistic')
        else:
            _check(a==b,'decision')
    for k,v in _stats(r,stage=='full').items():
        match(r[k],v)
