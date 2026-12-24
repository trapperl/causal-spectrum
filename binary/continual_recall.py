"""092. Learn two rules in a continuous world and recognize each on return."""
from base64 import b64decode, b64encode
from hashlib import sha256
from math import isclose
import re

import numpy as np

import adapt_novel
import continual_memory as mem
import frontier_flow as flow
import next_hidden as hidden
import shared_run


# Pretraining boards, independent scored boards, mean duration of nine intervals.
SIZES = dict(smoke=(16,4,6),pilot=(32,6,7),full=(128,24,8))
CAPACITIES = dict(bank=4, overwrite=1, familiar=0)
SIDE = flow.SIDE
# Active cells, then per method (hits and union for both forecasts, selected
# slot, creation, update, smallest mismatch count). Packed as little-endian u16.
WIDTH = 1+8*len(CAPACITIES)


def _check(ok,field):
    if not ok:
        raise ValueError('Invalid recall '+field)


def _public(seed,n,steps):
    x,rain,_ = flow.inputs(seed,n,steps)
    first = np.random.default_rng([seed,92001]).integers(2,size=((steps+1)//2,n),dtype='u1')
    return x,rain,np.stack([first,1-first],axis=1).reshape(-1,n)[:steps]


def _laws(seed,n,dwell):
    """Hidden onsets and rule order. Each new rule recurs after the other."""
    rng = np.random.default_rng([seed,92002])
    laws = np.empty((9*dwell,n),np.uint8)
    segments = np.empty_like(laws)
    for i in range(n):
        lengths = dwell+rng.permutation([-2,-1,0,1,2,-1,0,1,0])
        codes = np.empty(9,np.uint8)
        codes[::2] = np.r_[rng.permutation(3),rng.permutation(3)[:2]]
        codes[1::2] = np.tile(rng.permutation([3,4]),2)
        laws[:,i] = np.repeat(codes,lengths)
        segments[:,i] = np.repeat(np.arange(9),lengths)
    return laws,segments


def _lateral(forced,cmd):
    """New horizontal motion. Each grain can move one clear cell with the command."""
    out = forced.copy()
    for bit,d in enumerate((-1,1)):
        move = (forced==1) & np.roll(forced==0,-d,axis=2) & (cmd==bit)[:,None,None]
        out[move] = 0
        out[np.roll(move,d,axis=2)] = 1
    return out


def _reference(forced,cmd,law):
    """Scorer only. All three prediction methods have already committed."""
    seen = np.empty_like(forced)
    for k in range(5):
        ix = law==k
        if ix.any():
            x,c = forced[ix],cmd[ix]
            if k==4:
                seen[ix] = _lateral(x,c)
            elif k==3:
                seen[ix] = adapt_novel._reference(x,c)[0]
            else:
                seen[ix] = hidden._step(x,c,k)
    return seen


def _force(frame,rain):
    return np.ascontiguousarray(flow._force(frame[:,None,None],rain)[:,0,0])


def _retained(bank,pending,seen,forced,command):
    """Recognize by mismatch, then predict the next step before any count write.

    The choice here is local to this diagnostic. Neither the selected code nor
    its forecast is supplied to observe. No schedule or rule labels enter it.
    """
    mismatch = (flow._inside(pending.options)!=flow._inside(seen)[:,None]).sum((-2,-1))
    chosen = mismatch.argmin(1)
    _,probe = bank.predict(forced,command)
    prediction = probe.options[np.arange(len(seen)),chosen]
    _check(prediction.max()<=2,'unoccupied slot')
    prediction.setflags(write=False)
    return prediction


def _motion(active,pred,seen):
    correct = flow._inside(pred)==flow._inside(seen)
    # Starting cell is the true previous observation for both forecast modes.
    return ((active & correct).sum((1,2)),(active | ~correct).sum((1,2)))


def _experiment(seed,n,dwell,banks):
    steps = 9*dwell
    frame,rain,commands = _public(seed,n,steps)
    laws,_ = _laws(seed,n,dwell)
    truth,forecast = sha256(),sha256()
    log = np.zeros((steps,n,WIDTH),np.uint16)
    retained = {}
    for t in range(steps):
        edited = _force(frame,rain[t])
        locked = {k:b.predict(edited,commands[t]) for k,b in banks.items()}
        for pred,_ in locked.values():
            forecast.update(pred)
        seen = _reference(edited,commands[t],laws[t])
        truth.update(seen)
        active = flow._inside(frame)!=flow._inside(seen)
        log[t,:,0] = active.sum((1,2))
        following = {}
        if t+1<steps:
            source = _force(seen,rain[t+1])
            for k,b in banks.items():
                following[k] = _retained(b,locked[k][1],seen,source,commands[t+1])
                forecast.update(following[k])
        for m,(k,b) in enumerate(banks.items()):
            pred,pending = locked[k]
            row = log[t,:,1+8*m:9+8*m]
            row[:,0],row[:,1] = _motion(active,pred,seen)
            if t:
                row[:,2],row[:,3] = _motion(active,retained[k],seen)
            info = b.observe(pending,seen)
            for j,name in enumerate(('choice','created','updated','error'),4):
                row[:,j] = info[name]
        frame,retained = seen,following
    return dict(log=b64encode(log.astype('<u2').tobytes()).decode('ascii'),
                truth_sha256=truth.hexdigest(),forecast_sha256=forecast.hexdigest())


def _summary(active,rows,keep,probe=False):
    i = 2 if probe else 0
    hit,union = [np.where(keep[:,:,None],rows[:,:,:,j],0).sum(0) for j in (i,i+1)]
    _check((union>0).all() and keep.any(0).all(),'paired support')
    scores = hit/union
    return dict(transitions=int(keep.sum()),
                activity=float((active*keep).sum()/(keep.sum()*flow.INSIDE)),
                motion={k:float(v.mean()) for k,v in zip(CAPACITIES,scores.T)},
                paired={k:hidden._paired(scores[:,0]-v) for k,v in
                        zip(CAPACITIES,scores.T) if k!='bank'})


def _stats(r,scored):
    n,steps = r['boards'],r['steps']
    x = np.frombuffer(b64decode(r['log'],validate=True),dtype='<u2').reshape(steps,n,WIDTH)
    active = x[:,:,0]
    rows = x[:,:,1:].reshape(steps,n,len(CAPACITIES),8)
    _check(x.max()<=flow.INSIDE and not rows[0,:,:,2:4].any(),'cell counts')
    for i in (0,2):
        hit,union = rows[i//2:,:,:,i],rows[i//2:,:,:,i+1]
        actual = active[i//2:,:,None]
        _check((hit<=actual).all() and (union>=actual).all(),'motion bounds')
    laws,seg = _laws(r['seed'],n,steps//9)
    first = np.vstack([np.ones(n,bool),seg[1:]!=seg[:-1]])
    second = np.vstack([np.zeros(n,bool),first[:-1]])
    end = np.vstack([first[1:],np.ones(n,bool)])
    late = end | np.vstack([end[1:],np.zeros(n,bool)])
    familiar = laws<3
    new = ~familiar & (seg<5)
    back = ~familiar & (seg>=5)
    commands = _public(r['seed'],n,steps)[2]
    remembered = {}
    for i,(k,capacity) in enumerate(CAPACITIES.items()):
        choice,created,updated,error = rows[:,:,i,4:].transpose(2,0,1)
        record = r['memory'][k]
        _check((choice<3+capacity).all() and (created<=updated).all() and updated.max()<=1
               and (choice[updated==1]>=3).all() and created.sum()==record['creations']
               and updated.sum()==record['updates'],'memory log')
        occupied = mem.replay(choice,created,updated,error.astype(np.int64),commands,capacity,False)
        _check(record['occupied']==occupied,'occupied slots')
        # Tag the slot active at the end of the first encounter, for scoring
        # only. Any intervening write to that slot disqualifies pristine recall.
        recalled = []
        for code in (3,4):
            saved = np.argmax(new & end & (laws==code),axis=0)
            again = np.argmax(back & first & (laws==code),axis=0)
            slot = choice[saved,np.arange(n)]
            time = np.arange(steps)[:,None]
            wrote = (updated==1) & (choice==slot) & (time>saved) & (time<=again)
            same = choice[again,np.arange(n)]==slot
            recalled.append((slot>=3) & same & ~wrote.any(0))
        remembered[k] = dict(pristine_returns=int(np.sum(recalled)),
                             diagonal=int(recalled[0].sum()),lateral=int(recalled[1].sum()),
                             returns=2*n,created_on_familiar=int(created[familiar].sum()),
                             created_on_new=int(created[new].sum()),
                             created_on_return=int(created[back].sum()),
                             familiar_false_rate=float(created[familiar].mean()),
                             familiar_identification=float((choice[familiar]==laws[familiar]).mean()))
    masks = dict(all_steps=laws>=0, first_surprise=new & first, first_late=new & late,
                 return_surprise=back & first, return_next=back & second, return_late=back & late,
                 familiar_settled=familiar & ~first)
    summary = {k:_summary(active,rows,m) for k,m in masks.items()}
    for name,mask in [('strict',back),('strict_diagonal',back & (laws==3)),
                      ('strict_lateral',back & (laws==4)),('first_probe',new)]:
        summary[name] = _summary(active,rows,mask & second,True)
    decision = None
    if scored:
        def beats(key):
            row = summary[key]
            return row['motion']['bank']>=.8 and all(p['supported'] for p in row['paired'].values())
        f = summary['familiar_settled']
        p = f['paired']['familiar']
        first_late = summary['first_late']
        bank = remembered['bank']
        decision = dict(learning=first_late['motion']['bank']>=.8 and
                        first_late['paired']['familiar']['supported'],
                        strict=beats('strict'),online=beats('return_next'),
                        retained=bank['pristine_returns']>=.9*bank['returns'],
                        familiar=f['motion']['bank']>=.9 and p['gain']-2*p['se']>-.01,
                        stable=bank['familiar_false_rate']<=.01,
                        activity=summary['all_steps']['activity']>=.05)
        decision['passed'] = all(decision.values())
    return dict(summary=summary,remembered=remembered,decision=decision)


def _schedule(seed,n,dwell):
    h = sha256()
    for a in (*_public(seed,n,9*dwell),*_laws(seed,n,dwell)):
        h.update(a)
    return h.hexdigest()


def _evidence(r):
    return shared_run.digest(dict(
        records={k:r[k] for k in ('rule_sha256','truth_sha256','forecast_sha256',
                                    'schedule_sha256','log')},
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
    banks = {k:mem.Bank(ex.backend.devices,lut,shifts,n,capacity=c) for k,c in CAPACITIES.items()}
    data = _experiment(seed,n,dwell,banks)
    records = {k:b.record() for k,b in banks.items()}
    r = dict(train=train*6*hidden.CELLS,test=sum(v['lookup_cells'] for v in records.values()),
             seed=seed,boards=n,steps=9*dwell,side=SIDE,fit_seed=fit_seed,offsets=offsets,
             rule_sha256=sha256(lut).hexdigest(),rule_bytes=lut.nbytes,memory=records,
             schedule_sha256=_schedule(seed,n,dwell),**data)
    r['evidence_sha256'] = _evidence(r)
    r.update(_stats(r,stage=='full'))
    return r


def verify(stage,seed,r,models,selection):
    train,n,dwell = SIZES[stage]
    steps = 9*dwell
    fit_seed = flow.FIT_SEED if stage=='full' else seed
    _check((r['seed'],r['boards'],r['steps'],r['side'],r['fit_seed'])==
           (seed,n,steps,SIDE,fit_seed) and r['train']==train*6*hidden.CELLS and
           r['test']==14*n*SIDE**2*(2*steps-1) and r['rule_bytes']==flow.KEYS,'dimensions')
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
    _check(set(r['memory'])==set(CAPACITIES),'methods')
    for k,capacity in CAPACITIES.items():
        mem.verify(r['memory'][k],n,capacity,False,steps,2*steps-1,list(base['predict_ns']))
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
