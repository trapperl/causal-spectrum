"""084. Remember a hidden material through 128 steps of continuing flow."""
from hashlib import sha256
from math import isclose
import re

import numpy as np

import lag_sand as world
import next_hidden as hidden
import next_long as long
import shared_run
import shared_sand as sand


# Number of 64-square training boards, independent test boards and free steps.
SIZES = dict(smoke=(16,6,32), pilot=(32,8,48), full=(128,24,128))
SIDE = 128
INSIDE = (SIDE-4)*(SIDE-2)
GOALS = ((48,112,16,40), (48,112,88,112))
CODES = (0,3,1,2)
FIT_SEED = 18100000
FIT_DIGEST = '5b720ea5ebfd5c4d9b7e3cc310f0d78cb7856f3b3f6bdc177c060e95dace8f98'
FIT_ORDER = [128,64,192,129,65,256,127,63,191,193]
KEYS = 3**11
CONTROLS = ('blind','swapped')


def _check(ok, field):
    if not ok:
        raise ValueError('Invalid active sand '+field)


def inputs(seed, n, steps):
    """The entire intervention schedule is public and fixed before any forecast."""
    rng = np.random.default_rng([seed,84003])
    start = (rng.integers(8, size=(n,SIDE,SIDE))==0).astype(np.uint8)
    stones = rng.integers(200, size=(n,SIDE-4,SIDE-2))==0
    start[:,2:-2,1:-1][stones] = sand.WALL
    start[:,[0,-1]] = sand.WALL
    start[:,:,[0,-1]] = sand.WALL
    rain = np.random.default_rng([seed,84004]).integers(8, size=(steps,n,SIDE-2))==0
    bits = (np.array(CODES)[None,:] >> np.arange(1,-1,-1)[:,None]) & 1
    plans = np.repeat(bits.astype(np.uint8), steps//2, axis=0)
    return start, rain, plans


def compile_rule(model):
    """The predictor itself labels every possible ternary input tuple."""
    x = np.empty((KEYS,11), np.uint8)
    keys = np.arange(KEYS)
    for i in range(10,-1,-1):
        x[:,i] = keys%3
        keys //= 3
    lut = model.predict(x)
    _check(lut.shape==(KEYS,) and lut.dtype==np.uint8 and lut.max()<=2, 'compiled rule')
    return lut


def _force(frame, drops):
    # Overwrite only scheduled sites, on the current path's OWN state.
    out = frame.copy()
    out[...,1,1:-1] = np.where(drops[:,None,None,:],sand.GRAIN,out[...,1,1:-1])
    out[...,-2,1:-1] = sand.EMPTY
    return out


def _shifts(offsets):
    shifts = [long.displacement(k,SIDE) for k in offsets]
    shifts.insert(3,'material')
    return shifts


def _initial(start):
    return np.broadcast_to(start[:,None,None],(len(start),3,len(CODES),SIDE,SIDE))


def _cpu(lut, shifts, start, rain, plans):
    frame = _initial(start)
    law = np.arange(3, dtype=np.uint8)[None,:,None,None]
    out = np.empty((len(plans),*frame.shape),np.uint8)
    for t, cmd in enumerate(plans):
        flat = _force(frame,rain[t]).reshape(*frame.shape[:3],-1)
        key = np.zeros(flat.shape,np.int32)
        for lag in shifts:
            key *= 3
            if lag=='material':
                key += law
            elif lag is None:
                key += cmd[None,None,:,None]
            else:
                key += np.roll(flat,-lag,axis=-1)
        out[t] = lut[key].reshape(frame.shape)
        frame = out[t]
    return out


def _cuda(lut, shifts, start, rain, plans):
    import torch
    table = torch.as_tensor(lut,device='cuda')
    frame = torch.as_tensor(start,device='cuda')[:,None,None].expand(-1,3,len(CODES),-1,-1)
    drops = torch.as_tensor(rain,device='cuda')
    law = torch.arange(3,dtype=torch.int32,device='cuda')[None,:,None,None]
    out = torch.empty((len(plans),*frame.shape),dtype=torch.uint8,device='cuda')
    for t, cmd in enumerate(torch.as_tensor(plans,device='cuda')):
        forced = frame.contiguous().clone()
        forced[...,1,1:-1].masked_fill_(drops[t,:,None,None,:],sand.GRAIN)
        forced[...,-2,1:-1] = sand.EMPTY
        flat = forced.flatten(-2)
        key = torch.zeros_like(flat,dtype=torch.int32)
        for lag in shifts:
            key.mul_(3)
            if lag=='material':
                key.add_(law)
            elif lag is None:
                key.add_(cmd[None,None,:,None])
            else:
                key.add_(torch.roll(flat,-lag,-1))
        frame = table.index_select(0,key.flatten().long()).reshape_as(frame)
        out[t].copy_(frame)
    return out.cpu().numpy()


def _forecast(devices, lut, offsets, start, rain, plans):
    args = (lut,_shifts(offsets),start,rain,plans)
    path, ns = shared_run.timed('cpu',_cpu,*args)
    times = dict(cpu=ns)
    if 'cuda' in devices:
        other, times['cuda'] = shared_run.timed('cuda',_cuda,*args)
        _check(np.array_equal(path,other),'all CPU/CUDA forecast cells')
    path.setflags(write=False)
    return path, times


def _grains(frame):
    values = np.stack([(frame[...,y:v,x:u]==1).sum((-2,-1)) for y,v,x,u in GOALS],axis=2)
    values.setflags(write=False)
    return values


def _inside(f):
    # Remove the two intervention rows and the outer wall at BOTH endpoints.
    return f[...,2:-2,1:-1]


def _views(path, memory):
    recall = path[np.arange(len(path))[:,None],memory]
    a,b,c = path[:,0],path[:,1],path[:,2]
    # If all three symbols occur once, 0 wins the tie.
    majority = np.where((a==b)|(a==c),a,np.where(b==c,b,0))
    return dict(memory=recall, blind=majority[:,None], swapped=np.roll(recall,1,axis=1))


def _edits(frame, drops):
    # Count actual additions and removals separately for each predicted and true path.
    added = ((frame[...,1,1:-1]!=1)&drops[:,None,None,:]).sum(-1)
    removed = (frame[...,-2,1:-1]==1).sum(-1)
    return np.stack([added,removed],axis=-1)


def _motion(old, new, changed, before, after):
    called = before!=after
    matched = changed & (before==old) & (after==new)
    return np.stack([x.sum((2,3,4)) for x in (matched,changed|called)],axis=-1)


def _reference(start, rain, plans, paths, memory):
    """Score only after all imagined paths and decisions have been locked."""
    n = len(start)
    frame = _initial(start)
    prior = _views(_inside(frame),memory)
    edits = {k:np.zeros((*frame.shape[:3],2),np.int64) for k in ('memory','truth')}
    totals = {k:np.zeros((n,4,3,2),np.int64) for k in prior}
    active = np.zeros((n,4,3),np.int64)
    digest = sha256()
    for t,cmd in enumerate(plans):
        q = t*4//len(plans)
        edits['truth'] += _edits(frame,rain[t])
        p = paths[t-1] if t else frame
        edits['memory'] += _edits(p,rain[t])[np.arange(n)[:,None],memory]
        old = _inside(frame)
        source = _force(frame,rain[t])
        frame = np.stack([hidden._step(source[:,k].reshape(-1,SIDE,SIDE),np.tile(cmd,n),k)
                          for k in range(3)],axis=1).reshape(n,len(CODES),3,SIDE,SIDE).swapaxes(1,2)
        digest.update(frame.tobytes())
        new = _inside(frame)
        changed = old!=new
        active[:,q] += changed.sum((2,3,4))
        views = _views(_inside(paths[t]),memory)
        for name,forecast in views.items():
            totals[name][:,q] += _motion(old,new,changed,prior[name],forecast)
        prior = views
    count = lambda a: (a==1).sum((-2,-1)).tolist()
    mass = dict(initial=count(start), truth=count(frame),
                memory=count(paths[-1][np.arange(n)[:,None],memory]),
                edits={k:v.tolist() for k,v in edits.items()})
    return dict(truth_sha256=digest.hexdigest(),actual=_grains(frame).tolist(),
                terminal=hidden._terminal(_inside(paths[-1]),memory,_inside(frame)),
                active=active.tolist(), movement={k:v.tolist() for k,v in totals.items()},
                mass=mass)


def _stats(r,scored):
    base = hidden._stats(np.array(r['errors']),r['choices'],np.array(r['actual']),
                         r['terminal'],scored)
    cap = INSIDE*len(CODES)*(r['steps']//4)
    active = np.array(r['active'])/cap
    scores = {}
    for k,data in r['movement'].items():
        hit,union = np.array(data).sum(2).transpose(2,0,1)
        scores[k] = np.divide(hit,union,out=np.zeros_like(hit,float),where=union>0)
    late = scores['memory'][:,-1]
    pairs = {k:hidden._paired(late-scores[k][:,-1]) for k in CONTROLS}
    mass = r['mass']
    truth,predicted = [np.asarray(mass[k]) for k in ('truth','memory')]
    initial = np.asarray(mass['initial'])[:,None,None]
    net = {k:np.array(x)[...,0]-np.array(x)[...,1] for k,x in mass['edits'].items()}
    _check(np.array_equal(initial+net['truth'],truth) and (truth>0).all(), 'true flow balance')
    relative = float((np.abs(predicted-truth)/truth).mean())
    residual = float((np.abs(predicted-initial-net['memory'])/truth).mean())
    rates = active.mean((0,2))
    if scored:
        tests = base['decision']
        tests.update(activity=bool(rates.min()>=.05),
                     movement=bool(late.mean()>=.70 and all(x['supported'] for x in pairs.values())),
                     mass=relative<=.10 and residual<=.10)
        tests['passed'] = all(tests.values())
    return dict(**base,active_fraction=rates.tolist(), active_by_material=active.mean(0).tolist(),
                movement_iou={k:v.mean(0).tolist() for k,v in scores.items()},
                paired_movement=pairs, relative_mass_error=relative,
                relative_balance_error=residual)


def run(stage,seed,ex):
    train,n,steps = SIZES[stage]
    fit_seed = FIT_SEED if stage=='full' else seed
    model,offsets,boards = hidden._fit(ex,fit_seed,train)
    if stage=='full':
        _check(ex.records['conditional']['model']['sha256']==FIT_DIGEST and
               offsets==FIT_ORDER,'081 replay')
    lut = compile_rule(model)
    probe = sand.scenes(seed,84001,n,hidden.SIDE)
    cmd = np.random.default_rng([seed,84002]).integers(2,size=n,dtype=np.uint8)
    hypotheses = np.stack([hidden._predict(model,probe,cmd,k,offsets) for k in range(3)],axis=1)
    observed = np.stack([hidden._step(probe,cmd,k) for k in range(3)],axis=1)
    memory,errors = hidden.infer(observed,hypotheses)
    start,rain,plans = inputs(seed,n,steps)
    _check(len(set(map(bytes,np.concatenate([boards,probe]))))==train+n and
           len(set(map(bytes,start)))==n,'overlap')
    paths,times = _forecast(ex.backend.devices,lut,offsets,start,rain,plans)
    predicted = _grains(paths[-1])
    choices = hidden.choose(predicted,memory)
    r = dict(train=train*6*hidden.CELLS, test=n*3*len(CODES)*steps*SIDE**2, fit_seed=fit_seed,
             side=SIDE, test_boards=n, steps=steps, offsets=offsets, rule_bytes=lut.nbytes,
             codes=list(CODES), goals=[list(g) for g in GOALS], materials=list(hidden.LAWS),
             train_sha256=world._digest(boards), probe_sha256=world._digest(probe),
             observation_sha256=world._digest(observed), probe_commands=cmd.tolist(),
             rain_sha256=world._digest(rain), plans_sha256=world._digest(plans),
             start_sha256=world._digest(start), rule_sha256=world._digest(lut),
             forecast_sha256=sha256(paths).hexdigest(), rollout_ns=times, errors=errors.tolist(),
             memory=memory.tolist(), predicted=predicted.tolist(), choices=choices)
    r.update(_reference(start,rain,plans,paths,memory))
    r.update(_stats(r, stage=='full'))
    return r


def verify(stage,seed,result,models,selection):
    """Reconstruct plans, mass accounting, paired effects and gates from integer counts."""
    r = result
    train,n,steps = SIZES[stage]
    fit_seed = FIT_SEED if stage=='full' else seed
    _check((r['test_boards'],r['steps'],r['side'],r['rule_bytes'])==(n,steps,SIDE,KEYS)
           and r['train']==train*6*hidden.CELLS and r['test']==n*3*len(CODES)*steps*SIDE**2
           and r['fit_seed']==fit_seed and r['codes']==list(CODES)
           and r['goals']==[list(g) for g in GOALS] and r['materials']==list(hidden.LAWS),'design')
    offsets = r['offsets']
    _check(len(set(offsets))==len(offsets)==10 and 0<=min(offsets)<=max(offsets)<=256
           and selection==[dict(seed=fit_seed,rows=8192,candidates=257,selected=offsets)],'offsets')
    _check(set(models)=={'conditional'},'model names')
    model = models['conditional']
    rows = KEYS+n*3*hidden.CELLS
    _check(model['train']==r['train'] and model['score_rows']==rows and
           model['vote_entries']==3*rows and model['input_width']==11 and
           model['target_bytes']==[0,1,2] and model['model']['tables']==11 and
           r['rollout_ns'].keys()==model['predict_ns'].keys() and
           min(r['rollout_ns'].values())>0,'model')
    if stage=='full':
        _check(offsets==FIT_ORDER and model['model']['sha256']==FIT_DIGEST,'081 digest')
    for k in ('train','probe','observation','start','plans','rain','rule','forecast','truth'):
        _check(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']),'digest')
    cmd = np.random.default_rng([seed,84002]).integers(2,size=n,dtype=np.uint8)
    start,rain,plans = inputs(seed,n,steps)
    _check(r['probe_commands']==cmd.tolist() and world._digest(start)==r['start_sha256']
           and world._digest(rain)==r['rain_sha256'] and world._digest(plans)==r['plans_sha256'],
           'inputs')

    def counts(values,shape,maxval):
        a = np.asarray(values)
        _check(a.shape==shape and a.dtype.kind in 'iu' and a.min()>=0 and
               (a<=maxval).all(),'counts')
        return a

    errors = counts(r['errors'],(n,3,3),hidden.CELLS)
    ids = counts(r['memory'],(n,3),2)
    _check(np.array_equal(ids,errors.argmin(2)),'identification')
    p,a = [counts(r[k],(n,3,2,len(CODES)),64*24) for k in ('predicted','actual')]
    _check(r['choices']==hidden.choose(p,ids) and (a[:,2]==a[:,2,:,:1]).all(),'choices')
    terminal = r['terminal']
    denom = counts(terminal['divergent'],(n,),INSIDE*len(CODES))
    _check((denom>0).all() and set(terminal['hits'])==set(hidden.METHODS),'terminal')
    for k in hidden.METHODS:
        hits = counts(terminal['hits'][k],(n,3),denom[:,None])
        if k=='blind':
            _check((hits.sum(1)<=2*denom).all(),'blind ceiling')
    cap = INSIDE*len(CODES)*(steps//4)
    active = counts(r['active'],(n,4,3),cap)
    _check(set(r['movement'])=={'memory',*CONTROLS},'controls')
    for data in r['movement'].values():
        b = counts(data,(n,4,3,2),cap)
        _check((b[...,0]<=active).all() and (b[...,1]>=active).all(),'movement counts')
    mass = r['mass']
    _check(mass['initial']==(start==1).sum((1,2)).tolist(),'initial mass')
    for k in ('truth','memory'):
        counts(mass[k],(n,3,len(CODES)),SIDE**2)
        edits = counts(mass['edits'][k],(n,3,len(CODES),2),steps*(SIDE-2))
        _check((edits[...,0]<=rain.sum((0,2))[:,None,None]).all(),'rain bound')

    def match(got,want):
        if isinstance(want, dict):
            _check(got.keys()==want.keys(),'statistic keys')
            for k,v in want.items():
                match(got[k],v)
        elif isinstance(want, list):
            _check(len(got)==len(want),'statistic shape')
            for x,y in zip(got,want):
                match(x,y)
        elif isinstance(want, float):
            _check(isclose(got,want,rel_tol=0,abs_tol=1e-12),'statistic')
        else:
            _check(got==want,'decision or count')
    for k,v in _stats(r,stage=='full').items():
        match(r[k],v)
